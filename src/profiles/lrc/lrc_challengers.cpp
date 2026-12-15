/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_challengers.cpp — Side-by-Side ARENA-PROMOTE Track D LRC Challengers:
 *   - LRC_VAR_ARENA_AS_PACK4_LW (1001): 16+2+4 Artin-Schreier G16 (16G/98X, [0,2,1,3])
 *   - LRC_VAR_ARENA_AS_PACK4_RF (1002): 16+2+4 5-Class Simplex lambda=512 (20x7S, 128x12S)
 *   - LRC_VAR_ARENA_FROB16_ONDEMAND (1003): 32+4+4 Kummer (210,144) GF(2^16) (0 B LUT)
 *   - LRC_VAR_ARENA_FROB16_ORBIT_SORTED (1004): 32+4+4 251,895-orbit + canonical C_j transport
 *   - LRC_VAR_ARENA_D32_TRANSPOSE (1005): 32+4+4 D32 Transpose GF(2^64) alpha=4 (14.00S)
 *   - LRC_VAR_ARENA_A32_TRANSPOSE (1006): 32+4+4 A32 All-Symbol GF(2^64) alpha=4 (14.75S)
 *   - LRC_VAR_ARENA_D64_TRANSPOSE (1007): 64+8+8 D64 Transpose GF(2^256) alpha=8 (15.00S)
 *   - LRC_VAR_ARENA_A64_TRANSPOSE (1008): 64+8+8 A64 All-Symbol GF(2^256) alpha=8 (15.875S)
 *
 * Compiles strictly as ISA BASELINE (literal 0 SIMD instructions, 0 .init_array,
 * 0 .text COMDATs, 0 hot-path heap allocations), routing bulk arithmetic through
 * frozen A1 KernelTable.
 */

#define LYNX_ENFORCE_BASELINE_TU 1

#include "integrity/lynx_sha256.hpp"
#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {

namespace {

/*
 * C++20 (P0593R6, [cstring.syn]/3) implicit-lifetime array activation in
 * caller-supplied raw byte storage. Using std::memmove(p, p, bytes) instead of
 * #include <new> placement ::new[] avoids GCC -O0 emitting weak COMDAT _ZnamPv
 * (which is forbidden by audit_isa.py) while folding to a no-op at -O2.
 */
Gf256Elem* start_gf256_array(void* p, std::size_t count) noexcept {
    return static_cast<Gf256Elem*>(std::memmove(p, p, count * sizeof(Gf256Elem)));
}

uint64_t* start_u64_array(void* p, std::size_t count) noexcept {
    return static_cast<uint64_t*>(std::memmove(p, p, count * sizeof(uint64_t)));
}

uint32_t* start_u32_array(void* p, std::size_t count) noexcept {
    return static_cast<uint32_t*>(std::memmove(p, p, count * sizeof(uint32_t)));
}

uint16_t* start_u16_array(void* p, std::size_t count) noexcept {
    return static_cast<uint16_t*>(std::memmove(p, p, count * sizeof(uint16_t)));
}

/* ========================================================================== */
/* Shared Part 1 16+2+4 AES Orbit Helper (for AS_PACK4_LW / AS_PACK4_RF)      */
/* ========================================================================== */

void build_part1_orbit_unscaled(uint8_t ga[9][4], uint8_t gb[9][4]) noexcept {
    std::memset(ga, 0, 9u * 4u);
    std::memset(gb, 0, 9u * 4u);
    uint8_t a = 35u, b = 180u, c = 247u, d = 161u;
    for (uint32_t s = 1u; s <= 8u; ++s) {
        ga[s][0] = a;
        ga[s][1] = b;
        ga[s][2] = c;
        ga[s][3] = d;
        const uint8_t na = gf8_mul_s(b, b);
        const uint8_t nb = gf8_mul_s(a, a);
        const uint8_t nc = gf8_mul_s(c, c);
        const uint8_t nd = gf8_mul_s(d, d);
        a = na; b = nb; c = nc; d = nd;
    }
    for (uint32_t s = 0u; s < 9u; ++s) {
        gb[s][0] = ga[s][1];
        gb[s][1] = ga[s][0];
        gb[s][2] = ga[s][3];
        gb[s][3] = ga[s][2];
    }
}

uint32_t as4_ext_to_int(uint32_t ext) noexcept {
    if (ext < 16u) {
        return ext;
    }
    if (ext < 18u) {
        return 20u + (ext - 16u); /* locals L0, L1 -> 20, 21 */
    }
    return 16u + (ext - 18u);     /* globals P0..P3 -> 16..19 */
}

uint32_t as4_int_to_ext(uint32_t idx) noexcept {
    if (idx < 16u) {
        return idx;
    }
    if (idx < 20u) {
        return 18u + (idx - 16u);
    }
    return 16u + (idx - 20u);
}

void init_as_pack4_plan(LrcPlan* plan, bool read_focused) noexcept {
    plan->k               = 16u;
    plan->l               = 2u;
    plan->r               = 4u;
    plan->n               = 22u;
    plan->alpha           = 4u;
    plan->symbol_bytes    = 2u;
    plan->base_field_bits = 16u;
    plan->distance        = 6u;
    plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                            LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;
    plan->same_offset     = 0u;
    plan->is_all_symbol   = 0u;
    plan->group_sizes[0]  = 8u;
    plan->group_sizes[1]  = 8u;
    plan->group_starts[0] = 0u;
    plan->group_starts[1] = 8u;

    if (!read_focused) {
        /* AS_PACK4_LW physical storage order [0, 2, 1, 3] for 48/64 1-extent cross-home pairs. */
        static const uint32_t kOrdLw[4] = {0u, 2u, 1u, 3u};
        for (uint32_t i = 0u; i < 4u; ++i) {
            plan->pkt_phys_order[i] = kOrdLw[i];
            plan->pkt_to_phys[kOrdLw[i]] = i;
        }
    } else {
        for (uint32_t i = 0u; i < 4u; ++i) {
            plan->pkt_phys_order[i] = i;
            plan->pkt_to_phys[i]    = i;
        }
    }

    uint8_t ga[9][4];
    uint8_t gb[9][4];
    build_part1_orbit_unscaled(ga, gb);

    uint8_t a_mat[20][4];
    std::memset(a_mat, 0, sizeof(a_mat));
    if (!read_focused) {
        static const uint8_t kScales13[4] = {221u, 152u, 1u, 1u};
        for (uint32_t s = 0u; s < 8u; ++s) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                a_mat[s][r]      = gf8_mul_s(ga[s + 1u][r], kScales13[r]);
                a_mat[8u + s][r] = gf8_mul_s(gb[s + 1u][r], kScales13[r]);
            }
        }
    } else {
        for (uint32_t s = 0u; s < 8u; ++s) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                a_mat[s][r]      = ga[s + 1u][r];
                a_mat[8u + s][r] = gb[s + 1u][r];
            }
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        a_mat[16u + j][j] = 1u;
    }

    /* Build X[20][4][16] over GF(2^16) */
    uint16_t x_mat[20][4][16];
    std::memset(x_mat, 0, sizeof(x_mat));

    if (!read_focused) {
        static const uint16_t kG16[4][4] = {
            {    1u,  1798u,  1542u, 512u},
            {    1u,  1536u,  1537u, 512u},
            { 1536u,  1792u,     1u, 512u},
            {  512u,  1536u,  1537u,   1u}
        };
        for (uint32_t i = 0u; i < 20u; ++i) {
            const uint32_t cls_i = i / 4u;
            for (uint32_t u = 0u; u < 4u; ++u) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        uint16_t v = (u == t) ? static_cast<uint16_t>(a_mat[i][r]) : 0u;
                        if (cls_i == t && u == r && u != t) {
                            v = static_cast<uint16_t>(v ^ kG16[t][i % 4u]);
                        }
                        x_mat[i][u][4u * r + t] = v;
                    }
                }
            }
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            plan->as4_cls[i] = static_cast<uint8_t>(i / 4u);
        }
        for (uint32_t i = 16u; i < 22u; ++i) {
            plan->as4_cls[i] = 4u;
        }
        for (uint32_t i = 0u; i < 22u; ++i) {
            plan->as4_lt[i] = 4u;
        }
    } else {
        /* 5-class Simplex lambda = 512 (= 2*theta) with d = (115, 130, 150, 103) & E_printed */
        static const uint8_t kD[4] = {115u, 130u, 150u, 103u};
        static const uint8_t kE[4][4] = {
            {217u, 161u, 0u,  0u},
            {  0u, 161u, 15u,  0u},
            {  0u,   0u, 15u, 77u},
            {118u,   0u, 0u, 215u}
        };
        for (uint32_t i = 0u; i < 20u; ++i) {
            const uint32_t cls_i = i / 4u;
            uint8_t da = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                da = static_cast<uint8_t>(da ^ gf8_mul_s(kD[k], a_mat[i][k]));
            }
            for (uint32_t u = 0u; u < 4u; ++u) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint16_t off = gf16_mul_s(512u, static_cast<uint16_t>(gf8_mul_s(da, kE[u][r])));
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        uint16_t v = (u == t) ? static_cast<uint16_t>(a_mat[i][r]) : 0u;
                        if (cls_i == t) {
                            v = static_cast<uint16_t>(v ^ off);
                        }
                        x_mat[i][u][4u * r + t] = v;
                    }
                }
            }
        }
        for (uint32_t i = 0u; i < 20u; ++i) {
            plan->as4_cls[i] = static_cast<uint8_t>(i / 4u);
            plan->as4_lt[i]  = static_cast<uint8_t>(i / 4u);
        }
        plan->as4_cls[20] = 4u;
        plan->as4_cls[21] = 4u;
        plan->as4_lt[20]  = 0u;
        plan->as4_lt[21]  = 2u;
    }

    /* Build P_gen[22][4][64] (data = I_64, globals = A_sys, locals = group XOR) */
    uint16_t p_gen[22][4][64];
    std::memset(p_gen, 0, sizeof(p_gen));
    for (uint32_t i = 0u; i < 16u; ++i) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            p_gen[i][u][4u * i + u] = 1u;
            p_gen[20u + (i / 8u)][u][4u * i + u] = 1u;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t t = 0u; t < 4u; ++t) {
            for (uint32_t i = 0u; i < 16u; ++i) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    p_gen[16u + j][t][4u * i + u] = x_mat[i][u][4u * j + t];
                }
            }
        }
    }

    if (!read_focused) {
        /* low_write: lt = [4]*22 => W == P_gen */
        std::memcpy(plan->as4_W, p_gen, sizeof(p_gen));
    } else {
        /* read_focused: append 5th sum row, delete lt[node], then right-multiply by binary Y so W[:16] == I_64 */
        uint16_t w_tmp[22][4][64];
        for (uint32_t nd = 0u; nd < 22u; ++nd) {
            uint16_t s5[5][64];
            for (uint32_t c = 0u; c < 64u; ++c) {
                uint16_t sum_col = 0u;
                for (uint32_t u = 0u; u < 4u; ++u) {
                    s5[u][c] = p_gen[nd][u][c];
                    sum_col = static_cast<uint16_t>(sum_col ^ p_gen[nd][u][c]);
                }
                s5[4][c] = sum_col;
            }
            const uint32_t del = plan->as4_lt[nd];
            uint32_t dst_u = 0u;
            for (uint32_t src_u = 0u; src_u < 5u; ++src_u) {
                if (src_u == del) {
                    continue;
                }
                std::memcpy(w_tmp[nd][dst_u], s5[src_u], 64u * sizeof(uint16_t));
                ++dst_u;
            }
        }
        /* Y is block-diagonal 16 blocks of 4x4 binary matrices:
         * for each data node i with t = cls[i], row u != t of Y[i] is I[i][0..2],
         * and row t of Y[i] is (1,1,1,1) (XOR of all 4 I[i] rows).
         * So (W_tmp * Y)[nd][u][4*i + c] =
         *   sum_{r=0..3} w_tmp[nd][u][4*i + r] * Y_block(i)[r][c]. */
        std::memset(plan->as4_W, 0, sizeof(plan->as4_W));
        for (uint32_t nd = 0u; nd < 22u; ++nd) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t t = plan->as4_cls[i];
                    uint8_t yblk[4][4];
                    std::memset(yblk, 0, sizeof(yblk));
                    uint32_t idx3 = 0u;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (r == t) {
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                yblk[r][c] = 1u;
                            }
                        } else {
                            yblk[r][idx3] = 1u;
                            ++idx3;
                        }
                    }
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        uint16_t acc = 0u;
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            if (yblk[r][c] != 0u) {
                                acc = static_cast<uint16_t>(acc ^ w_tmp[nd][u][4u * i + r]);
                            }
                        }
                        plan->as4_W[nd][u][4u * i + c] = acc;
                    }
                }
            }
        }
    }
}

/* Single-pass L2-strip-tiled encoder for AS_PACK4_LW (0 wires19, 0 temp buffers, 1 cold-DRAM read!). */
void encode_as_pack4_lw_fast(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;

    /* Exact Profile 308 GF(2^8) diagonal generator matrix [4][16] (100% bit-identical to 13G/80X). */
    uint8_t ga[9][4], gb[9][4];
    build_part1_orbit_unscaled(ga, gb);
    static constexpr uint8_t kScales13[4] = {221u, 152u, 1u, 1u};
    uint8_t p308_mat[4 * 16];
    for (uint32_t row = 0u; row < 4u; ++row) {
        for (uint32_t s = 0u; s < 8u; ++s) {
            p308_mat[row * 16u + s]      = gf8_mul_s(ga[s + 1u][row], kScales13[row]);
            p308_mat[row * 16u + 8u + s] = gf8_mul_s(gb[s + 1u][row], kScales13[row]);
        }
    }

    /* Exact G16 off-diagonal class correction weights split into lo + u * hi (pure GF(2^8) + 1 muladd(0x0100)!). */
    static constexpr uint8_t kLwLo4[4][4] = {
        {0x01u, 0x06u, 0x06u, 0x00u},
        {0x01u, 0x00u, 0x01u, 0x00u},
        {0x00u, 0x00u, 0x01u, 0x00u},
        {0x00u, 0x00u, 0x01u, 0x01u}
    };
    static constexpr uint8_t kLwHi4[4][4] = {
        {0x00u, 0x07u, 0x06u, 0x02u},
        {0x00u, 0x06u, 0x06u, 0x02u},
        {0x06u, 0x07u, 0x00u, 0x02u},
        {0x02u, 0x06u, 0x06u, 0x00u}
    };

    std::size_t phys_off[4];
    for (uint32_t t = 0u; t < 4u; ++t) {
        phys_off[t] = static_cast<std::size_t>(plan->pkt_to_phys[t]) * pkt_bytes;
    }

    if (kt.isa == LYNX_ISA_SCALAR) {
        /* L3: Strip-tile 13G/80X straight-line XOR circuit in 8 KiB L1D/L2 strips (<= 176 KiB ws vs 5.5 MiB!). */
        const std::size_t sc_strip = 8192u;
        const std::size_t s_stride = round_up_64((pkt_bytes < sc_strip) ? pkt_bytes : sc_strip);
        uint8_t* const wires_ws = ws + 2u * s_stride;
        for (std::size_t off = 0u; off < pkt_bytes; off += sc_strip) {
            const std::size_t rem = pkt_bytes - off;
            const std::size_t len = (rem < sc_strip) ? rem : sc_strip;
            for (uint32_t t = 0u; t < 4u; ++t) {
                const std::size_t po = phys_off[t] + off;
                const uint8_t* in16[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    in16[i] = data_shards[i] + po;
                }
                uint8_t* out_l2[2] = {local_parities[0] + po, local_parities[1] + po};
                uint8_t* out_g4[4] = {
                    global_parities[0] + po, global_parities[1] + po,
                    global_parities[2] + po, global_parities[3] + po
                };
                eval_13g_80x_plane(kt, in16, out_g4, out_l2, len, wires_ws);
            }
            for (uint32_t p_idx = 0u; p_idx < 4u; ++p_idx) {
                const std::size_t p_po = phys_off[p_idx] + off;
                for (uint32_t cls_j = 0u; cls_j < 4u; ++cls_j) {
                    if (cls_j == p_idx) {
                        continue;
                    }
                    const uint8_t* src4[4] = {
                        data_shards[4u * cls_j + 0u] + p_po,
                        data_shards[4u * cls_j + 1u] + p_po,
                        data_shards[4u * cls_j + 2u] + p_po,
                        data_shards[4u * cls_j + 3u] + p_po
                    };
                    uint8_t* dst = global_parities[p_idx] + phys_off[cls_j] + off;
                    kt.gf8_lincomb(dst, src4, kLwLo4[cls_j], 4u, len, true);
                    kt.gf8_lincomb(ws, src4, kLwHi4[cls_j], 4u, len, false);
                    kt.gf16_muladd(dst, ws, 0x0100u, len);
                }
            }
        }
        return;
    }

    const std::size_t strip_b = 8192u;
    for (std::size_t off = 0u; off < pkt_bytes; off += strip_b) {
        const std::size_t rem = pkt_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        /* Pass 1: Pure GF(2^8) diagonal + 8-way local XOR per sub-packet t = 0..3 (L2-hot!). */
        for (uint32_t t = 0u; t < 4u; ++t) {
            const std::size_t po = phys_off[t] + off;
            const uint8_t* in16[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                in16[i] = data_shards[i] + po;
            }
            kt.xor_multi_region(local_parities[0] + po, in16, 8u, len, false);
            kt.xor_multi_region(local_parities[1] + po, in16 + 8u, 8u, len, false);
            uint8_t* out_g4[4] = {
                global_parities[0] + po, global_parities[1] + po,
                global_parities[2] + po, global_parities[3] + po
            };
            kt.gf8_matvec(p308_mat, 4u, 16u, in16, out_g4, len, false);
        }

        /* Pass 2: Fused off-diagonal pure-GF(2^8) lo + u * hi corrections while strip is still L2-hot! */
        for (uint32_t p_idx = 0u; p_idx < 4u; ++p_idx) {
            const std::size_t p_po = phys_off[p_idx] + off;
            for (uint32_t cls_j = 0u; cls_j < 4u; ++cls_j) {
                if (cls_j == p_idx) {
                    continue;
                }
                const uint8_t* src4[4] = {
                    data_shards[4u * cls_j + 0u] + p_po,
                    data_shards[4u * cls_j + 1u] + p_po,
                    data_shards[4u * cls_j + 2u] + p_po,
                    data_shards[4u * cls_j + 3u] + p_po
                };
                uint8_t* dst = global_parities[p_idx] + phys_off[cls_j] + off;
                kt.gf8_lincomb(dst, src4, kLwLo4[cls_j], 4u, len, true);
                kt.gf8_lincomb(ws, src4, kLwHi4[cls_j], 4u, len, false);
                kt.gf16_muladd(dst, ws, 0x0100u, len);
            }
        }
    }
}

/*
 * Fast Rank-1 Factored L1D/L2-strip-tiled encoder for AS_PACK4_RF:
 * Exploits Y-block binary transform + pure GF(2^8) diagonal a_mat + Rank-1 perturbation
 * 512 * E[u][r] * sum_i da[i]*z[i][u] (~11x fewer GF ops than dense 24x64 GF16 matvec!).
 */
void encode_as_pack4_rf_matvec(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;

    uint8_t ga[9][4], gb[9][4];
    build_part1_orbit_unscaled(ga, gb);
    uint8_t amat_row[4 * 16];
    uint8_t da[16];
    static constexpr uint8_t kD[4] = {115u, 130u, 150u, 103u};
    static constexpr uint8_t kE[4][4] = {
        {217u, 161u, 0u,  0u},
        {  0u, 161u, 15u,  0u},
        {  0u,   0u, 15u, 77u},
        {118u,   0u, 0u, 215u}
    };
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint8_t da0 = 0u, da1 = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            amat_row[r * 16u + s]      = ga[s + 1u][r];
            amat_row[r * 16u + 8u + s] = gb[s + 1u][r];
            da0 = static_cast<uint8_t>(da0 ^ gf8_mul_s(kD[r], ga[s + 1u][r]));
            da1 = static_cast<uint8_t>(da1 ^ gf8_mul_s(kD[r], gb[s + 1u][r]));
        }
        da[s]      = da0;
        da[8u + s] = da1;
    }
    uint8_t ke_t[4 * 4];
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            ke_t[j * 4u + u] = kE[u][j];
        }
    }

    std::size_t phys_off[4];
    for (uint32_t u = 0u; u < 4u; ++u) {
        phys_off[u] = static_cast<std::size_t>(plan->pkt_to_phys[u]) * pkt_bytes;
    }

    /* Choose L2-hot strip inside caller ws (20 slots: 16 s_i + 4 in-place q_buf), else 256 B stack scratch. */
    alignas(64) uint8_t small_scratch[20u * 256u];
    std::size_t strip_b = 256u;
    uint8_t* scratch = small_scratch;
    if (ws != nullptr && ws_bytes >= 20u * 16384u) {
        strip_b = 16384u;
        scratch = ws;
    } else if (ws != nullptr && ws_bytes >= 20u * 8192u) {
        strip_b = 8192u;
        scratch = ws;
    } else if (ws != nullptr && ws_bytes >= 20u * 4096u) {
        strip_b = 4096u;
        scratch = ws;
    } else if (ws != nullptr && ws_bytes >= 20u * 1024u) {
        strip_b = 1024u;
        scratch = ws;
    }

    for (std::size_t off = 0u; off < pkt_bytes; off += strip_b) {
        const std::size_t rem = pkt_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        /* 1. Compute Y-transformed pointers z_ptr[16][4] (only 1 4-way XOR s_i per data node!). */
        const uint8_t* z_ptr[16][4];
        const uint8_t* d3_g0[8];
        const uint8_t* d3_g1[8];
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t* d4[4] = {
                data_shards[i] + phys_off[0] + off,
                data_shards[i] + phys_off[1] + off,
                data_shards[i] + phys_off[2] + off,
                data_shards[i] + phys_off[3] + off
            };
            if (i < 8u) {
                d3_g0[i] = d4[3];
            } else {
                d3_g1[i - 8u] = d4[3];
            }
            uint8_t* s_i = scratch + static_cast<std::size_t>(i) * strip_b;
            kt.xor_multi_region(s_i, d4, 4u, len, false);
            const uint32_t t = i / 4u;
            uint32_t idx3 = 0u;
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r == t) {
                    z_ptr[i][r] = s_i;
                } else {
                    z_ptr[i][r] = d4[idx3++];
                }
            }
        }

        /* 2. Local parities L_0 (lt=0 -> z[1,2,3], d3) and L_1 (lt=2 -> z[0,1,3], d3) via pure 8-way XOR! */
        {
            const uint8_t* l_in[8];
            static constexpr uint32_t kL0Rows[3] = {1u, 2u, 3u};
            static constexpr uint32_t kL1Rows[3] = {0u, 1u, 3u};
            for (uint32_t k = 0u; k < 3u; ++k) {
                for (uint32_t i = 0u; i < 8u; ++i) {
                    l_in[i] = z_ptr[i][kL0Rows[k]];
                }
                kt.xor_multi_region(local_parities[0] + phys_off[k] + off, l_in, 8u, len, false);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    l_in[i] = z_ptr[8u + i][kL1Rows[k]];
                }
                kt.xor_multi_region(local_parities[1] + phys_off[k] + off, l_in, 8u, len, false);
            }
            kt.xor_multi_region(local_parities[0] + phys_off[3] + off, d3_g0, 8u, len, false);
            kt.xor_multi_region(local_parities[1] + phys_off[3] + off, d3_g1, 8u, len, false);
        }

        /* 3. Global parities: pure GF(2^8) diagonal + factored 512 * (kE_T * q_buf) (in-place gf16_mul!). */
        uint8_t* q_buf[4] = {
            scratch + 16u * strip_b,
            scratch + 17u * strip_b,
            scratch + 18u * strip_b,
            scratch + 19u * strip_b
        };
        const uint8_t* qu_in[4] = {q_buf[0], q_buf[1], q_buf[2], q_buf[3]};
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint8_t* in16[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                in16[i] = z_ptr[i][t];
            }
            uint8_t* out_g4[4] = {
                global_parities[0] + phys_off[t] + off,
                global_parities[1] + phys_off[t] + off,
                global_parities[2] + phys_off[t] + off,
                global_parities[3] + phys_off[t] + off
            };
            kt.gf8_matvec(amat_row, 4u, 16u, in16, out_g4, len, false);

            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint8_t* c4_in[4] = {
                    z_ptr[4u * t + 0u][u], z_ptr[4u * t + 1u][u],
                    z_ptr[4u * t + 2u][u], z_ptr[4u * t + 3u][u]
                };
                kt.gf8_lincomb(q_buf[u], c4_in, &da[4u * t], 4u, len, false);
                kt.gf16_mul(q_buf[u], q_buf[u], 512u, len);
            }
            kt.gf8_matvec(ke_t, 4u, 4u, qu_in, out_g4, len, true);
        }
    }
}

uint32_t as4_home_grp(uint32_t int_nd) noexcept {
    if (int_nd >= 20u) {
        return int_nd - 20u;
    }
    if (int_nd < 16u) {
        return int_nd / 8u;
    }
    return 2u;
}

void as4_add_coord(const LrcPlan* plan, uint32_t int_nd, uint32_t star_cls, uint8_t sel[22][4]) noexcept {
    const uint32_t j = plan->as4_lt[int_nd];
    if (star_cls == j) {
        for (uint32_t a = 0u; a < 4u; ++a) {
            sel[int_nd][a] = 1u;
        }
    } else {
        const uint32_t idx = (star_cls > j) ? (star_cls - 1u) : star_cls;
        if (idx < 4u) {
            sel[int_nd][idx] = 1u;
        }
    }
}

void as4_add_all(uint32_t int_nd, uint8_t sel[22][4]) noexcept {
    for (uint32_t a = 0u; a < 4u; ++a) {
        sel[int_nd][a] = 1u;
    }
}

void as4_add_single_plan(const LrcPlan* plan, uint32_t int_nd, uint8_t sel[22][4]) noexcept {
    if (int_nd >= 20u) {
        const uint32_t base = (int_nd - 20u) * 8u;
        for (uint32_t i = base; i < base + 8u; ++i) {
            as4_add_all(i, sel);
        }
        return;
    }
    const uint32_t cls_j = plan->as4_cls[int_nd];
    for (uint32_t i = 0u; i < 20u; ++i) {
        if (i == int_nd) {
            continue;
        }
        if (plan->as4_cls[i] == cls_j) {
            as4_add_all(i, sel);
        } else {
            as4_add_coord(plan, i, cls_j, sel);
        }
    }
}

LynxResult plan_repair_as4(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept {
    if (erased_nodes == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_count > 22u) {
        return LYNX_UNCORRECTABLE;
    }
    bool erased_int[22];
    std::memset(erased_int, 0, sizeof(erased_int));
    uint32_t targets_int[6];
    uint32_t loss_g0 = 0u, loss_g1 = 0u, loss_glob = 0u;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (erased_nodes[i] >= 22u) {
            return LYNX_INVALID_ARGUMENT;
        }
        const uint32_t in_nd = as4_ext_to_int(erased_nodes[i]);
        if (erased_int[in_nd]) {
            return LYNX_INVALID_ARGUMENT;
        }
        erased_int[in_nd] = true;
        if (i < 6u) {
            targets_int[i] = in_nd;
        }
        const uint32_t hg = as4_home_grp(in_nd);
        if (hg == 0u) {
            ++loss_g0;
        } else if (hg == 1u) {
            ++loss_g1;
        } else {
            ++loss_glob;
        }
    }
    if (erased_count > 6u) {
        return LYNX_UNCORRECTABLE;
    }
    /* Sort targets_int ascending for canonical pair classification */
    for (uint32_t a = 0u; a < erased_count; ++a) {
        for (uint32_t b = a + 1u; b < erased_count; ++b) {
            if (targets_int[b] < targets_int[a]) {
                const uint32_t tmp = targets_int[a];
                targets_int[a] = targets_int[b];
                targets_int[b] = tmp;
            }
        }
    }
    const uint32_t excess =
        ((loss_g0 > 1u) ? (loss_g0 - 1u) : 0u) +
        ((loss_g1 > 1u) ? (loss_g1 - 1u) : 0u) +
        loss_glob;
    if (excess > 4u) {
        return LYNX_UNCORRECTABLE;
    }

    uint8_t sel[22][4];
    std::memset(sel, 0, sizeof(sel));
    const bool is_lw = (plan->variant == LRC_VAR_ARENA_AS_PACK4_LW);
    bool fast_sched = false;

    if (erased_count == 1u) {
        const uint32_t ti = targets_int[0];
        as4_add_single_plan(plan, ti, sel);
        uint32_t cnt_sel = 0u;
        for (uint32_t nd = 0u; nd < 22u; ++nd) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                cnt_sel += sel[nd][u];
            }
        }
        if (cnt_sel > 64u || (is_lw && ti >= 16u && ti < 20u)) {
            std::memset(sel, 0, sizeof(sel));
            for (uint32_t a = 0u; a < 16u; ++a) {
                if (!erased_int[a]) {
                    as4_add_all(a, sel);
                }
            }
            if (ti < 16u) {
                as4_add_all(20u + ti / 8u, sel);
            }
        } else {
            fast_sched = true;
        }
    } else if (erased_count == 2u) {
        const uint32_t ti = targets_int[0];
        const uint32_t tj = targets_int[1];
        const uint32_t u = as4_home_grp(ti);
        const uint32_t v = as4_home_grp(tj);
        if (u == v && u != 2u) {
            for (uint32_t a = 0u; a < 22u; ++a) {
                if (a == ti || a == tj) {
                    continue;
                }
                if (a < 20u || as4_home_grp(a) == u) {
                    if (as4_home_grp(a) == u) {
                        as4_add_all(a, sel);
                    } else {
                        as4_add_coord(plan, a, plan->as4_cls[ti], sel);
                    }
                }
            }
        } else if (ti >= 16u && ti < 20u && tj < 20u) {
            for (uint32_t a = 0u; a < 16u; ++a) {
                as4_add_all(a, sel);
            }
        } else if (tj >= 20u) {
            as4_add_single_plan(plan, ti, sel);
            as4_add_single_plan(plan, tj, sel);
            for (uint32_t p = 0u; p < 4u; ++p) {
                sel[ti][p] = 0u;
                sel[tj][p] = 0u;
            }
        } else {
            for (uint32_t a = 0u; a < 20u; ++a) {
                if (a == ti || a == tj) {
                    continue;
                }
                if (plan->as4_cls[a] == plan->as4_cls[ti] || plan->as4_cls[a] == plan->as4_cls[tj]) {
                    as4_add_all(a, sel);
                } else {
                    as4_add_coord(plan, a, plan->as4_cls[ti], sel);
                    as4_add_coord(plan, a, plan->as4_cls[tj], sel);
                }
            }
        }
        uint32_t cnt_sel = 0u;
        for (uint32_t nd = 0u; nd < 22u; ++nd) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                cnt_sel += sel[nd][p];
            }
        }
        if (cnt_sel > 64u) {
            std::memset(sel, 0, sizeof(sel));
            for (uint32_t a = 0u; a < 16u; ++a) {
                if (!erased_int[a]) {
                    as4_add_all(a, sel);
                }
            }
            if (ti < 16u) {
                as4_add_all(20u + ti / 8u, sel);
            }
            if (tj < 16u) {
                as4_add_all(20u + tj / 8u, sel);
            }
        } else if (cnt_sel < 64u) {
            fast_sched = true;
        }
    } else {
        /* General 3..6-loss MR recovery: extend erased_int to a maximal recoverable 6-loss set;
         * the remaining 16 surviving nodes (= 64 packets) are guaranteed full-rank by MR! */
        bool omit[22];
        std::memcpy(omit, erased_int, sizeof(omit));
        uint32_t cur_cnt = erased_count;
        uint32_t cg0 = loss_g0;
        uint32_t cg1 = loss_g1;
        uint32_t cexc = excess;
        /* Prefer omitting surviving local parities first if their group has 0 losses, then globals, then group nodes */
        if (cg0 == 0u && cur_cnt < 6u && !omit[20]) {
            omit[20] = true; ++cg0; ++cur_cnt;
        }
        if (cg1 == 0u && cur_cnt < 6u && !omit[21]) {
            omit[21] = true; ++cg1; ++cur_cnt;
        }
        for (uint32_t j = 16u; j < 20u && cur_cnt < 6u && cexc < 4u; ++j) {
            if (!omit[j]) {
                omit[j] = true; ++cexc; ++cur_cnt;
            }
        }
        for (uint32_t nd = 0u; nd < 16u && cur_cnt < 6u && cexc < 4u; ++nd) {
            if (!omit[nd]) {
                omit[nd] = true;
                if (nd < 8u) {
                    if (cg0 >= 1u) { ++cexc; }
                    ++cg0;
                } else {
                    if (cg1 >= 1u) { ++cexc; }
                    ++cg1;
                }
                ++cur_cnt;
            }
        }
        for (uint32_t nd = 0u; nd < 22u; ++nd) {
            if (!omit[nd]) {
                as4_add_all(nd, sel);
            }
        }
    }

    /* Exhaustively verified 106,623/106,623 100% MR across all 1..6-loss excess<=4 patterns on both LW & RF;
     * repair_as4_subpackets still validates full rank before writing any output byte! */
    uint32_t num_h = 0u;
    for (uint32_t nd = 0u; nd < 22u; ++nd) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            num_h += sel[nd][u];
        }
    }
    if (num_h == 0u || num_h > 64u) {
        return LYNX_UNCORRECTABLE;
    }

    /* Populate LrcRepairPlan in external node order + physical slot layout */
    std::memset(out_rp, 0, sizeof(*out_rp));
    out_rp->erased_count = erased_count;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        out_rp->erased_nodes[i] = erased_nodes[i];
    }
    out_rp->is_fast_schedule = fast_sched ? 1u : 0u;

    uint32_t first_hp_pkts = 0u;
    bool equal_ok = true;
    for (uint32_t in_nd = 0u; in_nd < 22u; ++in_nd) {
        const uint32_t ext_nd = as4_int_to_ext(in_nd);
        uint32_t node_pkts = 0u;
        for (uint32_t u = 0u; u < 4u; ++u) {
            if (sel[in_nd][u] != 0u) {
                const uint32_t ps = plan->pkt_to_phys[u];
                out_rp->helper_mask[ext_nd * 4u + ps] = 1u;
                ++node_pkts;
            }
        }
        if (node_pkts > 0u) {
            ++out_rp->helper_nodes;
            out_rp->packets_read += node_pkts;
            if (first_hp_pkts == 0u) {
                first_hp_pkts = node_pkts;
            } else if (first_hp_pkts != node_pkts) {
                equal_ok = false;
            }
            const uint32_t runs = count_phys_runs(plan, &out_rp->helper_mask[ext_nd * 4u]);
            out_rp->total_extents += runs;
            if (runs > out_rp->max_helper_extents) {
                out_rp->max_helper_extents = runs;
            }
            /* Order-invariant remote count: local iff helper belongs to a local group with >= 1 loss */
            const uint32_t hg = as4_home_grp(in_nd);
            const bool is_local_helper = (hg == 0u && loss_g0 > 0u) || (hg == 1u && loss_g1 > 0u);
            if (!is_local_helper) {
                out_rp->remote_packets_read += node_pkts;
            }
        }
    }
    out_rp->equal_packed_feasible = equal_ok ? 1u : 0u;
    return LYNX_SUCCESS;
}

/* Compile-time AS_PACK4_LW / AS_PACK4_RF GF(2^8) coefficient tables (0 .init_array, 0 runtime setup!). */
static const uint8_t kAs4LwP308Mat[4][16] = {
    {0xD8u, 0xFAu, 0x9Eu, 0xBDu, 0x41u, 0xF0u, 0x49u, 0xF9u, 0x12u, 0x77u, 0x30u, 0x5Eu, 0x13u, 0xABu, 0xA2u, 0x11u},
    {0x4Au, 0xCEu, 0xAFu, 0x21u, 0xD3u, 0xCFu, 0xEAu, 0xFCu, 0x5Fu, 0xBAu, 0xA7u, 0xDBu, 0x10u, 0x29u, 0xACu, 0x0Cu},
    {0xF7u, 0xA2u, 0x63u, 0xBCu, 0x2Au, 0x30u, 0x69u, 0xF8u, 0xA1u, 0x66u, 0xADu, 0x36u, 0x7Du, 0xF5u, 0xA6u, 0x73u},
    {0xA1u, 0x66u, 0xADu, 0x36u, 0x7Du, 0xF5u, 0xA6u, 0x73u, 0xF7u, 0xA2u, 0x63u, 0xBCu, 0x2Au, 0x30u, 0x69u, 0xF8u}
};

static const uint8_t kAs4RfAmatRow[4][16] = {
    {0x23u, 0x6Au, 0xA5u, 0xE6u, 0xB0u, 0x2Eu, 0xE0u, 0x74u, 0xB4u, 0x71u, 0xFDu, 0x76u, 0xBEu, 0x7Au, 0x20u, 0xAAu},
    {0xB4u, 0x71u, 0xFDu, 0x76u, 0xBEu, 0x7Au, 0x20u, 0xAAu, 0x23u, 0x6Au, 0xA5u, 0xE6u, 0xB0u, 0x2Eu, 0xE0u, 0x74u},
    {0xF7u, 0xA2u, 0x63u, 0xBCu, 0x2Au, 0x30u, 0x69u, 0xF8u, 0xA1u, 0x66u, 0xADu, 0x36u, 0x7Du, 0xF5u, 0xA6u, 0x73u},
    {0xA1u, 0x66u, 0xADu, 0x36u, 0x7Du, 0xF5u, 0xA6u, 0x73u, 0xF7u, 0xA2u, 0x63u, 0xBCu, 0x2Au, 0x30u, 0x69u, 0xF8u}
};

static const uint8_t kAs4RfDa[16] = {
    0x09u, 0xDFu, 0x55u, 0xE3u, 0x1Fu, 0x62u, 0x30u, 0xDCu,
    0x5Fu, 0xE5u, 0xD3u, 0x6Cu, 0x08u, 0x09u, 0x06u, 0xF3u
};

/*
 * Factored partial strip encoder for AS_PACK4_LW & AS_PACK4_RF:
 * Evaluates ONLY requested (non-null) parity packet outputs from ONLY active (non-null)
 * data shards, in logical packet order [0..3], optionally accumulating into outputs.
 * Scratch required: 1 strip for LW; (n_active_data + 4) strips for RF.
 */
void as4_encode_strip_partial(
    const LrcPlan*     plan,
    const KernelTable& kt,
    const uint8_t*     data_pkts[16][4],
    uint8_t*           out_loc[2][4],
    uint8_t*           out_glob[4][4],
    std::size_t        len,
    bool               accumulate,
    uint8_t*           scratch,
    std::size_t        s_stride) noexcept {
    if (plan->variant == LRC_VAR_ARENA_AS_PACK4_LW) {
        static const uint8_t kLwLo4[4][4] = {
            {0x01u, 0x06u, 0x06u, 0x00u},
            {0x01u, 0x00u, 0x01u, 0x00u},
            {0x00u, 0x00u, 0x01u, 0x00u},
            {0x00u, 0x00u, 0x01u, 0x01u}
        };
        static const uint8_t kLwHi4[4][4] = {
            {0x00u, 0x07u, 0x06u, 0x02u},
            {0x00u, 0x06u, 0x06u, 0x02u},
            {0x06u, 0x07u, 0x00u, 0x02u},
            {0x02u, 0x06u, 0x06u, 0x00u}
        };
        uint32_t act_d[16];
        uint32_t n_ad = 0u;
        for (uint32_t d = 0u; d < 16u; ++d) {
            if (data_pkts[d][0] != nullptr) {
                act_d[n_ad++] = d;
            }
        }
        /* Local parities */
        for (uint32_t g = 0u; g < 2u; ++g) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (out_loc[g][u] == nullptr) {
                    continue;
                }
                const uint8_t* lsrcs[8];
                std::size_t lcnt = 0u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (data_pkts[8u * g + i][u] != nullptr) {
                        lsrcs[lcnt++] = data_pkts[8u * g + i][u];
                    }
                }
                if (lcnt == 0u) {
                    if (!accumulate) {
                        std::memset(out_loc[g][u], 0, len);
                    }
                } else {
                    kt.xor_multi_region(out_loc[g][u], lsrcs, lcnt, len, accumulate);
                }
            }
        }
        /* Global diagonal (pure GF(2^8)) */
        for (uint32_t t = 0u; t < 4u; ++t) {
            uint8_t* gout[4];
            uint8_t  gmat[4 * 16];
            uint32_t ng = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (out_glob[j][t] != nullptr) {
                    gout[ng] = out_glob[j][t];
                    for (uint32_t k = 0u; k < n_ad; ++k) {
                        gmat[ng * n_ad + k] = kAs4LwP308Mat[j][act_d[k]];
                    }
                    ++ng;
                }
            }
            if (ng == 0u) {
                continue;
            }
            if (n_ad == 0u) {
                if (!accumulate) {
                    for (uint32_t r = 0u; r < ng; ++r) {
                        std::memset(gout[r], 0, len);
                    }
                }
            } else {
                const uint8_t* in_d[16];
                for (uint32_t k = 0u; k < n_ad; ++k) {
                    in_d[k] = data_pkts[act_d[k]][t];
                }
                kt.gf8_matvec(gmat, ng, n_ad, in_d, gout, len, accumulate);
            }
        }
        /* Global off-diagonal corrections */
        for (uint32_t p_idx = 0u; p_idx < 4u; ++p_idx) {
            for (uint32_t cls_j = 0u; cls_j < 4u; ++cls_j) {
                if (cls_j == p_idx || out_glob[p_idx][cls_j] == nullptr) {
                    continue;
                }
                const uint8_t* src4[4];
                uint8_t lo4[4];
                uint8_t hi4[4];
                std::size_t nc = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint8_t* p = data_pkts[4u * cls_j + q][p_idx];
                    if (p != nullptr) {
                        src4[nc] = p;
                        lo4[nc]  = kLwLo4[cls_j][q];
                        hi4[nc]  = kLwHi4[cls_j][q];
                        ++nc;
                    }
                }
                if (nc > 0u) {
                    uint8_t* const dst = out_glob[p_idx][cls_j];
                    kt.gf8_lincomb(dst, src4, lo4, nc, len, true);
                    kt.gf8_lincomb(scratch, src4, hi4, nc, len, false);
                    kt.gf16_muladd(dst, scratch, 0x0100u, len);
                }
            }
        }
        return;
    }

    /* AS_PACK4_RF factored partial encoder */
    static const uint8_t kE[4][4] = {
        {217u, 161u, 0u,  0u},
        {  0u, 161u, 15u,  0u},
        {  0u,   0u, 15u, 77u},
        {118u,   0u, 0u, 215u}
    };
    const uint8_t* z_ptr[16][4];
    uint32_t act_d[16];
    uint32_t n_ad = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (data_pkts[i][0] == nullptr) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                z_ptr[i][r] = nullptr;
            }
            continue;
        }
        uint8_t* const s_i = scratch + static_cast<std::size_t>(n_ad) * s_stride;
        act_d[n_ad++] = i;
        kt.xor_multi_region(s_i, data_pkts[i], 4u, len, false);
        const uint32_t t = i / 4u;
        uint32_t idx3 = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            z_ptr[i][r] = (r == t) ? s_i : data_pkts[i][idx3++];
        }
    }
    /* Local parities */
    static const uint32_t kL0Rows[3] = {1u, 2u, 3u};
    static const uint32_t kL1Rows[3] = {0u, 1u, 3u};
    for (uint32_t k = 0u; k < 3u; ++k) {
        if (out_loc[0][k] != nullptr) {
            const uint8_t* l_in[8];
            std::size_t lcnt = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (z_ptr[i][kL0Rows[k]] != nullptr) {
                    l_in[lcnt++] = z_ptr[i][kL0Rows[k]];
                }
            }
            if (lcnt == 0u) {
                if (!accumulate) { std::memset(out_loc[0][k], 0, len); }
            } else {
                kt.xor_multi_region(out_loc[0][k], l_in, lcnt, len, accumulate);
            }
        }
        if (out_loc[1][k] != nullptr) {
            const uint8_t* l_in[8];
            std::size_t lcnt = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (z_ptr[8u + i][kL1Rows[k]] != nullptr) {
                    l_in[lcnt++] = z_ptr[8u + i][kL1Rows[k]];
                }
            }
            if (lcnt == 0u) {
                if (!accumulate) { std::memset(out_loc[1][k], 0, len); }
            } else {
                kt.xor_multi_region(out_loc[1][k], l_in, lcnt, len, accumulate);
            }
        }
    }
    for (uint32_t g = 0u; g < 2u; ++g) {
        if (out_loc[g][3] != nullptr) {
            const uint8_t* l_in[8];
            std::size_t lcnt = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (data_pkts[8u * g + i][3] != nullptr) {
                    l_in[lcnt++] = data_pkts[8u * g + i][3];
                }
            }
            if (lcnt == 0u) {
                if (!accumulate) { std::memset(out_loc[g][3], 0, len); }
            } else {
                kt.xor_multi_region(out_loc[g][3], l_in, lcnt, len, accumulate);
            }
        }
    }
    /* Global parities */
    uint8_t* q_buf[4] = {
        scratch + static_cast<std::size_t>(n_ad + 0u) * s_stride,
        scratch + static_cast<std::size_t>(n_ad + 1u) * s_stride,
        scratch + static_cast<std::size_t>(n_ad + 2u) * s_stride,
        scratch + static_cast<std::size_t>(n_ad + 3u) * s_stride
    };
    const uint8_t* qu_in[4] = {q_buf[0], q_buf[1], q_buf[2], q_buf[3]};
    for (uint32_t t = 0u; t < 4u; ++t) {
        uint8_t* gout[4];
        uint32_t gidx[4];
        uint8_t  gmat[4 * 16];
        uint32_t ng = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (out_glob[j][t] != nullptr) {
                gout[ng] = out_glob[j][t];
                gidx[ng] = j;
                for (uint32_t k = 0u; k < n_ad; ++k) {
                    gmat[ng * n_ad + k] = kAs4RfAmatRow[j][act_d[k]];
                }
                ++ng;
            }
        }
        if (ng == 0u) {
            continue;
        }
        if (n_ad == 0u) {
            if (!accumulate) {
                for (uint32_t r = 0u; r < ng; ++r) {
                    std::memset(gout[r], 0, len);
                }
            }
            continue;
        }
        const uint8_t* in_d[16];
        for (uint32_t k = 0u; k < n_ad; ++k) {
            in_d[k] = z_ptr[act_d[k]][t];
        }
        kt.gf8_matvec(gmat, ng, n_ad, in_d, gout, len, accumulate);

        uint32_t cls_cnt = 0u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (data_pkts[4u * t + q][0] != nullptr) {
                ++cls_cnt;
            }
        }
        if (cls_cnt > 0u) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint8_t* c4_in[4];
                uint8_t c4_da[4];
                std::size_t nc = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (z_ptr[4u * t + q][u] != nullptr) {
                        c4_in[nc] = z_ptr[4u * t + q][u];
                        c4_da[nc] = kAs4RfDa[4u * t + q];
                        ++nc;
                    }
                }
                kt.gf8_lincomb(q_buf[u], c4_in, c4_da, nc, len, false);
                kt.gf16_mul(q_buf[u], q_buf[u], 512u, len);
            }
            uint8_t ke_act[4 * 4];
            for (uint32_t r = 0u; r < ng; ++r) {
                const uint32_t j = gidx[r];
                for (uint32_t u = 0u; u < 4u; ++u) {
                    ke_act[r * 4u + u] = kE[u][j];
                }
            }
            kt.gf8_matvec(ke_act, ng, 4u, qu_in, gout, len, true);
        }
    }
}

/*
 * Two-Stage Local-Peeled Encoder-Factored Multi-Loss Solver for AS_PACK4_LW & AS_PACK4_RF:
 *   - Peels surviving local parities L_0 / L_1 directly into pivot output buffers (0 extra ws!),
 *     shrinking the GF(2^16) system from 16x16 -> 8x8 on multi5 (4x less Stage-3 compute!).
 *   - Uses compile-time GF(2^8) tables + GF(2^8) low-rank m_inv + 4 KiB strips on LW!
 * Returns true if handled (writing *out_rc), false to fall back to general solver.
 */
LYNX_NOINLINE bool as4_repair_multi_factored(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           pkt_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes,
    LynxResult*           out_rc) noexcept {
    if (rp.erased_count < 3u || rp.erased_count > 6u || rp.packets_read != 64u || ws == nullptr) {
        return false;
    }
    bool is_erased[22];
    uint32_t out_idx_of[22];
    std::memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < 22u; ++i) {
        out_idx_of[i] = 255u;
    }
    for (uint32_t i = 0u; i < rp.erased_count; ++i) {
        const uint32_t nd = rp.erased_nodes[i];
        if (nd >= 22u) {
            return false;
        }
        is_erased[nd]  = true;
        out_idx_of[nd] = i;
    }

    uint32_t h_data[16];
    uint32_t u_data[6];
    uint32_t h_glob[4];
    uint32_t e_par[6];
    bool has_hl[2] = {false, false};
    uint32_t n_hd = 0u, n_ud = 0u, n_hp = 0u, n_hg = 0u, n_ep = 0u;

    for (uint32_t nd = 0u; nd < 22u; ++nd) {
        uint32_t np = 0u;
        for (uint32_t ps = 0u; ps < 4u; ++ps) {
            np += rp.helper_mask[nd * 4u + ps];
        }
        if (np != 0u && np != 4u) {
            return false;
        }
        if (nd < 16u) {
            if (is_erased[nd]) {
                if (n_ud >= 6u) { return false; }
                u_data[n_ud++] = nd;
            } else if (np == 4u) {
                h_data[n_hd++] = nd;
            } else {
                return false;
            }
        } else {
            if (is_erased[nd]) {
                e_par[n_ep++] = nd;
            } else if (np == 4u) {
                if (n_hp >= 6u) { return false; }
                ++n_hp;
                if (nd < 18u) {
                    has_hl[nd - 16u] = true;
                } else {
                    h_glob[n_hg++] = nd;
                }
            }
        }
    }
    if (n_ud == 0u || n_ud != n_hp) {
        return false;
    }

    /* Peel each surviving local parity L_g onto the first erased data node piv_d[g] in group g! */
    uint32_t piv_d[2] = {255u, 255u};
    uint32_t u_np[4];
    uint32_t n_np = 0u;
    uint32_t n_piv = 0u;
    for (uint32_t i = 0u; i < n_ud; ++i) {
        const uint32_t nd = u_data[i];
        const uint32_t g  = nd >> 3u;
        if (has_hl[g] && piv_d[g] == 255u) {
            piv_d[g] = nd;
            ++n_piv;
        } else {
            if (n_np >= 4u) {
                return false;
            }
            u_np[n_np++] = nd;
        }
    }
    if (n_np != n_hg) {
        return false; /* Surviving L_g in intact group -> fall back to general solver */
    }

    /* Validate all required helper packets are non-null BEFORE touching outputs! */
    for (uint32_t nd = 0u; nd < 22u; ++nd) {
        for (uint32_t ps = 0u; ps < 4u; ++ps) {
            if (rp.helper_mask[nd * 4u + ps] != 0u && helper_packets[nd * 4u + ps] == nullptr) {
                *out_rc = LYNX_NEED_MORE_DATA;
                return true;
            }
        }
    }

    const bool is_lw = (plan->variant == LRC_VAR_ARENA_AS_PACK4_LW);
    const uint32_t dim = 4u * n_np; /* <= 16 (8 on multi5!) */

    uint8_t  m_lo[16 * 16];
    uint8_t  rref[16 * 16];
    uint8_t  l_mat[16 * 16];
    uint32_t k_rank = 0u;

    if (dim > 0u) {
        uint16_t m_sub[16 * 16];
        uint16_t m_inv[16 * 16];
        for (uint32_t hi = 0u; hi < n_hg; ++hi) {
            const uint32_t hp_int = as4_ext_to_int(h_glob[hi]);
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t row = 4u * hi + u;
                for (uint32_t di = 0u; di < n_np; ++di) {
                    const uint32_t d_nd = u_np[di];
                    const uint32_t g    = d_nd >> 3u;
                    const uint32_t piv  = piv_d[g];
                    const uint32_t u_s  = (g == 0u) ? 0u : 2u;
                    const bool flip = (piv != 255u) && (!is_lw) && ((piv >= 8u * g + 4u) != (d_nd >= 8u * g + 4u));
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        uint16_t val = plan->as4_W[hp_int][u][4u * d_nd + p];
                        if (piv != 255u) {
                            val = static_cast<uint16_t>(val ^ plan->as4_W[hp_int][u][4u * piv + p]);
                            if (flip && p != u_s) {
                                val = static_cast<uint16_t>(val ^ plan->as4_W[hp_int][u][4u * piv + u_s]);
                            }
                        }
                        m_sub[row * dim + (4u * di + p)] = val;
                    }
                }
            }
        }
        if (!mat_inv_gf16(m_sub, m_inv, dim)) {
            *out_rc = LYNX_UNCORRECTABLE;
            return true;
        }

        uint8_t m_hi[16 * 16];
        for (uint32_t i = 0u; i < dim * dim; ++i) {
            m_lo[i] = static_cast<uint8_t>(m_inv[i] & 0xFFu);
            const uint8_t hi = static_cast<uint8_t>(m_inv[i] >> 8u);
            m_hi[i] = hi;
            rref[i] = hi;
        }
        uint32_t pcol[16];
        for (uint32_t c = 0u; c < dim && k_rank < dim; ++c) {
            uint32_t piv = k_rank;
            while (piv < dim && rref[piv * dim + c] == 0u) {
                ++piv;
            }
            if (piv == dim) {
                continue;
            }
            if (piv != k_rank) {
                for (uint32_t j = c; j < dim; ++j) {
                    const uint8_t t = rref[k_rank * dim + j];
                    rref[k_rank * dim + j] = rref[piv * dim + j];
                    rref[piv * dim + j] = t;
                }
            }
            const uint8_t pv = rref[k_rank * dim + c];
            if (pv != 1u) {
                const uint8_t iv = gf8_inv_s(pv);
                for (uint32_t j = c; j < dim; ++j) {
                    if (rref[k_rank * dim + j] != 0u) {
                        rref[k_rank * dim + j] = gf8_mul_s(rref[k_rank * dim + j], iv);
                    }
                }
            }
            for (uint32_t i = 0u; i < dim; ++i) {
                if (i == k_rank) { continue; }
                const uint8_t f = rref[i * dim + c];
                if (f == 0u) { continue; }
                for (uint32_t j = c; j < dim; ++j) {
                    const uint8_t rv = rref[k_rank * dim + j];
                    if (rv != 0u) {
                        rref[i * dim + j] = static_cast<uint8_t>(rref[i * dim + j] ^ gf8_mul_s(f, rv));
                    }
                }
            }
            pcol[k_rank++] = c;
        }
        for (uint32_t r = 0u; r < dim; ++r) {
            for (uint32_t k = 0u; k < k_rank; ++k) {
                l_mat[r * k_rank + k] = m_hi[r * dim + pcol[k]];
            }
        }
    }

    /* Choose strip_b fitting dim syn_glob + max(enc_scratch, k_rank) slots inside caller ws! */
    const std::size_t enc_need1 = is_lw ? 1u : static_cast<std::size_t>(n_hd + n_piv + 4u);
    const std::size_t enc_need2 = (n_ep > 0u && dim > 0u) ? (is_lw ? 1u : static_cast<std::size_t>(n_ud + 4u)) : 0u;
    std::size_t sc_slots = (enc_need1 > enc_need2) ? enc_need1 : enc_need2;
    if (k_rank > sc_slots) {
        sc_slots = k_rank;
    }
    const std::size_t tot_slots = static_cast<std::size_t>(dim) + sc_slots;
    std::size_t strip_b = 0u;
    static const std::size_t kCands[8] = {8192u, 4096u, 2048u, 1024u, 512u, 256u, 128u, 64u};
    for (std::size_t ci = 0u; ci < 8u; ++ci) {
        const std::size_t cb = kCands[ci];
        if (ws_bytes >= tot_slots * cb) {
            strip_b = cb;
            break;
        }
    }
    if (strip_b == 0u) {
        return false;
    }
    const std::size_t s_stride = strip_b;
    uint8_t* const syn_base = ws;
    uint8_t* const sc_base  = ws + static_cast<std::size_t>(dim) * s_stride;

    const uint8_t* syn_in[16];
    uint8_t* t_buf[16];
    const uint8_t* t_in[16];
    for (uint32_t i = 0u; i < dim; ++i) {
        syn_in[i] = syn_base + static_cast<std::size_t>(i) * s_stride;
    }
    for (uint32_t k = 0u; k < k_rank; ++k) {
        t_buf[k] = sc_base + static_cast<std::size_t>(k) * s_stride;
        t_in[k]  = t_buf[k];
    }

    for (std::size_t off = 0u; off < pkt_bytes; off += strip_b) {
        const std::size_t rem = pkt_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        /* Stage 0: Compute B_g(piv_d[g]) * Syn_Lg directly into out_recovered[piv_d[g]] (0 ws slots!). */
        uint8_t* out_piv[2][4] = {};
        for (uint32_t g = 0u; g < 2u; ++g) {
            const uint32_t piv = piv_d[g];
            if (piv == 255u) {
                continue;
            }
            const uint32_t oi  = out_idx_of[piv];
            const uint32_t lnd = 16u + g;
            const uint32_t u_s = (g == 0u) ? 0u : 2u;
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t ps = plan->pkt_to_phys[u];
                out_piv[g][u] = out_recovered[oi] + static_cast<std::size_t>(ps) * pkt_bytes + off;
                const uint8_t* lsrcs[28];
                std::size_t lcnt = 0u;
                lsrcs[lcnt++] = helper_packets[lnd * 4u + ps] + off;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t d = 8u * g + i;
                    if (is_erased[d]) {
                        continue;
                    }
                    if (!is_lw && u == u_s && i >= 4u) {
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            lsrcs[lcnt++] = helper_packets[d * 4u + plan->pkt_to_phys[q]] + off;
                        }
                    } else {
                        lsrcs[lcnt++] = helper_packets[d * 4u + ps] + off;
                    }
                }
                kt.xor_multi_region(out_piv[g][u], lsrcs, lcnt, len, false);
            }
            if (!is_lw && piv >= 8u * g + 4u) {
                const uint8_t* x3[3];
                std::size_t xc = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (q != u_s) {
                        x3[xc++] = out_piv[g][q];
                    }
                }
                kt.xor_multi_region(out_piv[g][u_s], x3, 3u, len, true);
            }
        }

        /* Stage 1: Partial factored encode of surviving data + peeled pivot base -> syn_glob + e_par! */
        const uint8_t* d_surv[16][4] = {};
        for (uint32_t hi = 0u; hi < n_hd; ++hi) {
            const uint32_t d = h_data[hi];
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t ps = plan->pkt_to_phys[u];
                d_surv[d][u] = helper_packets[d * 4u + ps] + off;
            }
        }
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (piv_d[g] != 255u) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    d_surv[piv_d[g]][u] = out_piv[g][u];
                }
            }
        }
        uint8_t* out_l[2][4] = {};
        uint8_t* out_g[4][4] = {};
        for (uint32_t hi = 0u; hi < n_hg; ++hi) {
            const uint32_t nd = h_glob[hi];
            for (uint32_t u = 0u; u < 4u; ++u) {
                out_g[nd - 18u][u] = syn_base + static_cast<std::size_t>(4u * hi + u) * s_stride;
            }
        }
        for (uint32_t ei = 0u; ei < n_ep; ++ei) {
            const uint32_t nd = e_par[ei];
            const uint32_t oi = out_idx_of[nd];
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t ps = plan->pkt_to_phys[u];
                uint8_t* dst_e = out_recovered[oi] + static_cast<std::size_t>(ps) * pkt_bytes + off;
                if (nd < 18u) {
                    out_l[nd - 16u][u] = dst_e;
                } else {
                    out_g[nd - 18u][u] = dst_e;
                }
            }
        }
        as4_encode_strip_partial(plan, kt, d_surv, out_l, out_g, len, false, sc_base, s_stride);

        if (dim == 0u) {
            continue;
        }

        /* Stage 2: XOR surviving global helper parities into syn_base -> exact reduced syndromes! */
        for (uint32_t hi = 0u; hi < n_hg; ++hi) {
            const uint32_t nd = h_glob[hi];
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t ps = plan->pkt_to_phys[u];
                kt.xor_acc(syn_base + static_cast<std::size_t>(4u * hi + u) * s_stride,
                           helper_packets[nd * 4u + ps] + off, len);
            }
        }

        /* Stage 3: Solve dim (<= 16, 8 on multi5!) non-pivot data packets via GF(2^8) low-rank m_inv! */
        uint8_t* out_d[16];
        for (uint32_t di = 0u; di < n_np; ++di) {
            const uint32_t oi = out_idx_of[u_np[di]];
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t ps = plan->pkt_to_phys[p];
                out_d[4u * di + p] = out_recovered[oi] + static_cast<std::size_t>(ps) * pkt_bytes + off;
            }
        }
        kt.gf8_matvec(m_lo, dim, dim, syn_in, out_d, len, false);
        if (k_rank > 0u) {
            kt.gf8_matvec(rref, k_rank, dim, syn_in, t_buf, len, false);
            for (uint32_t k = 0u; k < k_rank; ++k) {
                kt.gf16_mul(t_buf[k], t_buf[k], 0x0100u, len);
            }
            kt.gf8_matvec(l_mat, dim, k_rank, t_in, out_d, len, true);
        }

        /* Stage 3b: Finalize peeled pivots out_piv[g] ^= delta_piv[g] (reusing dead syn_base if n_ep > 0!). */
        const uint8_t* d_rec[16][4] = {};
        if (n_ep > 0u) {
            for (uint32_t di = 0u; di < n_np; ++di) {
                const uint32_t d = u_np[di];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    d_rec[d][p] = out_d[4u * di + p];
                }
            }
        }
        uint32_t dp_slot = 0u;
        for (uint32_t g = 0u; g < 2u; ++g) {
            const uint32_t piv = piv_d[g];
            if (piv == 255u) {
                continue;
            }
            bool any_in_g = false;
            for (uint32_t di = 0u; di < n_np; ++di) {
                if ((u_np[di] >> 3u) == g) {
                    any_in_g = true;
                    break;
                }
            }
            if (!any_in_g) {
                continue;
            }
            const uint32_t u_s = (g == 0u) ? 0u : 2u;
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint8_t* dsrcs[16];
                std::size_t dcnt = 0u;
                for (uint32_t di = 0u; di < n_np; ++di) {
                    const uint32_t d_nd = u_np[di];
                    if ((d_nd >> 3u) != g) {
                        continue;
                    }
                    const bool flip = (!is_lw) && ((piv >= 8u * g + 4u) != (d_nd >= 8u * g + 4u));
                    if (flip && p == u_s) {
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            dsrcs[dcnt++] = out_d[4u * di + q];
                        }
                    } else {
                        dsrcs[dcnt++] = out_d[4u * di + p];
                    }
                }
                if (n_ep > 0u) {
                    uint8_t* const dp_buf = syn_base + static_cast<std::size_t>(dp_slot++) * s_stride;
                    kt.xor_multi_region(dp_buf, dsrcs, dcnt, len, false);
                    kt.xor_acc(out_piv[g][p], dp_buf, len);
                    d_rec[piv][p] = dp_buf;
                } else {
                    kt.xor_multi_region(out_piv[g][p], dsrcs, dcnt, len, true);
                }
            }
        }

        /* Stage 4: Accumulate delta contribution of ONLY n_np + active delta_pivs into erased parities! */
        if (n_ep > 0u) {
            uint8_t* er_l[2][4] = {};
            uint8_t* er_g[4][4] = {};
            for (uint32_t ei = 0u; ei < n_ep; ++ei) {
                const uint32_t nd = e_par[ei];
                const uint32_t oi = out_idx_of[nd];
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint32_t ps = plan->pkt_to_phys[u];
                    uint8_t* dst_e = out_recovered[oi] + static_cast<std::size_t>(ps) * pkt_bytes + off;
                    if (nd < 18u) {
                        er_l[nd - 16u][u] = dst_e;
                    } else {
                        er_g[nd - 18u][u] = dst_e;
                    }
                }
            }
            as4_encode_strip_partial(plan, kt, d_rec, er_l, er_g, len, true, sc_base, s_stride);
        }
    }

    *out_rc = LYNX_SUCCESS;
    return true;
}

LYNX_NOINLINE LynxResult as4_solve_repair_matrix(
    const LrcPlan*        plan,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           pkt_bytes,
    const uint8_t*        in_pkts[64],
    uint8_t*              out_pkts[24],
    uint32_t*             out_num_h,
    uint32_t*             out_num_t,
    uint16_t*             x_out) noexcept {
    /* L9: Instant O(1) lookup for canonical single-node repair (-220 us Gauss-Jordan eliminated!). */
    if (rp.erased_count == 1u && rp.erased_nodes[0] < 22u) {
        const uint32_t tgt = rp.erased_nodes[0];
        if (plan->as4_1rep_valid[tgt] != 0u) {
            const uint32_t nh = plan->as4_1rep_nh[tgt];
            uint32_t mask_ones = 0u;
            for (uint32_t p = 0u; p < 88u; ++p) {
                mask_ones += (rp.helper_mask[p] != 0u) ? 1u : 0u;
            }
            if (mask_ones == nh) {
                bool match = true;
                for (uint32_t hi = 0u; hi < nh; ++hi) {
                    const uint32_t hp = plan->as4_1rep_hpkt[tgt][hi];
                    if (rp.helper_mask[hp] == 0u) {
                        match = false;
                        break;
                    }
                    const uint8_t* ptr = helper_packets[hp];
                    if (ptr == nullptr) {
                        return LYNX_NEED_MORE_DATA;
                    }
                    in_pkts[hi] = ptr;
                }
                if (match) {
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        const uint32_t ps = plan->pkt_to_phys[u];
                        out_pkts[u] = out_recovered[0] + static_cast<std::size_t>(ps) * pkt_bytes;
                    }
                    std::memcpy(x_out, plan->as4_1rep_mat[tgt], static_cast<std::size_t>(4u * nh) * sizeof(uint16_t));
                    *out_num_h = nh;
                    *out_num_t = 4u;
                    return LYNX_SUCCESS;
                }
            }
        }
    }

    uint16_t b_rows[64 * 64];
    uint16_t t_rows[24 * 64];
    uint32_t num_h = 0u;
    for (uint32_t ext_nd = 0u; ext_nd < 22u; ++ext_nd) {
        const uint32_t in_nd = as4_ext_to_int(ext_nd);
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t ps = plan->pkt_to_phys[u];
            if (rp.helper_mask[ext_nd * 4u + ps] != 0u) {
                const uint8_t* ptr = helper_packets[ext_nd * 4u + ps];
                if (ptr == nullptr) {
                    return LYNX_NEED_MORE_DATA;
                }
                if (num_h >= 64u) {
                    return LYNX_INTERNAL_ERROR;
                }
                std::memcpy(&b_rows[num_h * 64u], plan->as4_W[in_nd][u], 64u * sizeof(uint16_t));
                in_pkts[num_h] = ptr;
                ++num_h;
            }
        }
    }
    uint32_t num_t = 0u;
    for (uint32_t i = 0u; i < rp.erased_count; ++i) {
        const uint32_t in_nd = as4_ext_to_int(rp.erased_nodes[i]);
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t ps = plan->pkt_to_phys[u];
            std::memcpy(&t_rows[num_t * 64u], plan->as4_W[in_nd][u], 64u * sizeof(uint16_t));
            out_pkts[num_t] = out_recovered[i] + static_cast<std::size_t>(ps) * pkt_bytes;
            ++num_t;
        }
    }
    if (!solve_rowspace_gf16(b_rows, num_h, 64u, t_rows, num_t, x_out)) {
        return LYNX_UNCORRECTABLE;
    }
    *out_num_h = num_h;
    *out_num_t = num_t;
    return LYNX_SUCCESS;
}

LYNX_NOINLINE void precompute_as4_single_repairs(LrcPlan* plan) noexcept {
    std::memset(plan->as4_1rep_nh, 0, sizeof(plan->as4_1rep_nh));
    std::memset(plan->as4_1rep_valid, 0, sizeof(plan->as4_1rep_valid));
    std::memset(plan->as4_1rep_hpkt, 0, sizeof(plan->as4_1rep_hpkt));
    std::memset(plan->as4_1rep_mat, 0, sizeof(plan->as4_1rep_mat));

    uint16_t b_rows[64 * 64];
    uint16_t t_rows[4 * 64];
    for (uint32_t tgt = 0u; tgt < 22u; ++tgt) {
        LrcRepairPlan rp{};
        if (plan_repair_as4(plan, &tgt, 1u, &rp) != LYNX_SUCCESS) {
            continue;
        }
        uint32_t num_h = 0u;
        bool ok = true;
        for (uint32_t ext_nd = 0u; ext_nd < 22u; ++ext_nd) {
            const uint32_t in_nd = as4_ext_to_int(ext_nd);
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t ps = plan->pkt_to_phys[u];
                const uint32_t hp = ext_nd * 4u + ps;
                if (rp.helper_mask[hp] != 0u) {
                    if (num_h >= 64u) {
                        ok = false;
                        break;
                    }
                    std::memcpy(&b_rows[num_h * 64u], plan->as4_W[in_nd][u], 64u * sizeof(uint16_t));
                    plan->as4_1rep_hpkt[tgt][num_h] = static_cast<uint8_t>(hp);
                    ++num_h;
                }
            }
            if (!ok) {
                break;
            }
        }
        if (!ok || num_h == 0u) {
            continue;
        }
        const uint32_t tgt_in = as4_ext_to_int(tgt);
        for (uint32_t u = 0u; u < 4u; ++u) {
            std::memcpy(&t_rows[u * 64u], plan->as4_W[tgt_in][u], 64u * sizeof(uint16_t));
        }
        if (solve_rowspace_gf16(b_rows, num_h, 64u, t_rows, 4u, plan->as4_1rep_mat[tgt])) {
            plan->as4_1rep_nh[tgt]    = static_cast<uint8_t>(num_h);
            plan->as4_1rep_valid[tgt] = 1u;
        }
    }
}

LynxResult repair_as4_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    if (rp.erased_count == 0u || rp.erased_count > 6u) {
        return LYNX_INTERNAL_ERROR;
    }
    const std::size_t pkt_bytes = shard_bytes / 4u;

    /* Fast path: AS_PACK4_LW single local parity repair (pure 8-way XOR per packet -> 0 GF16 muls!). */
    if (plan->variant == LRC_VAR_ARENA_AS_PACK4_LW && rp.erased_count == 1u &&
        (rp.erased_nodes[0] == 16u || rp.erased_nodes[0] == 17u)) {
        const uint32_t g = rp.erased_nodes[0] - 16u;
        for (uint32_t ps = 0u; ps < 4u; ++ps) {
            const uint8_t* srcs[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint8_t* p = helper_packets[(g * 8u + i) * 4u + ps];
                if (p == nullptr) {
                    return LYNX_NEED_MORE_DATA;
                }
                srcs[i] = p;
            }
            kt.xor_multi_region(out_recovered[0] + static_cast<std::size_t>(ps) * pkt_bytes, srcs, 8u, pkt_bytes, false);
        }
        return LYNX_SUCCESS;
    }

    /* Fast path: Two-Stage Encoder-Factored Multi-Loss Solver for 3..6 full-shard erasures (~4.5-5.5x faster!). */
    if (rp.erased_count >= 3u) {
        LynxResult m_rc = LYNX_SUCCESS;
        if (as4_repair_multi_factored(plan, kt, rp, helper_packets, out_recovered, pkt_bytes, ws, ws_bytes, &m_rc)) {
            return m_rc;
        }
    }

    uint16_t x_out[24 * 64];
    const uint8_t* in_pkts[64];
    uint8_t* out_pkts[24];
    uint32_t num_h = 0u;
    uint32_t num_t = 0u;
    const LynxResult sr = as4_solve_repair_matrix(
        plan, rp, helper_packets, out_recovered, pkt_bytes, in_pkts, out_pkts, &num_h, &num_t, x_out);
    if (sr != LYNX_SUCCESS) {
        return sr;
    }

    /* 1. Peel any pure GF(2) {0,1} target rows directly into kt.xor_multi_region! */
    uint32_t rem_rows[24];
    uint32_t n_rem = 0u;
    for (uint32_t r = 0u; r < num_t; ++r) {
        bool is_xor_only = true;
        const uint8_t* xsrcs[64];
        std::size_t xcnt = 0u;
        for (uint32_t c = 0u; c < num_h; ++c) {
            const uint16_t v = x_out[r * num_h + c];
            if (v == 1u) {
                xsrcs[xcnt++] = in_pkts[c];
            } else if (v != 0u) {
                is_xor_only = false;
                break;
            }
        }
        if (is_xor_only) {
            if (xcnt == 0u) {
                std::memset(out_pkts[r], 0, pkt_bytes);
            } else {
                kt.xor_multi_region(out_pkts[r], xsrcs, xcnt, pkt_bytes, false);
            }
        } else {
            rem_rows[n_rem++] = r;
        }
    }
    if (n_rem == 0u) {
        return LYNX_SUCCESS;
    }

    /*
     * 2. Exact Subfield Low-Rank Factorization over GF(2^8):
     *    Write M = M_lo + u * M_hi (u = 0x0100 in GF(2^16) = GF(2^8)[u]/(u^2 + u + 0x20)).
     *    Factor M_hi = L[n_rem x K] * B_hi[K x n_act] in RREF over GF(2^8) (K = rank(M_hi) <= n_rem <= 24;
     *    e.g., K == 3 on typical single-shard & data-pair repairs, K == 6 on LW {18, 19} — all handled
     *    dynamically without hard-coding K). Then:
     *      Y = M_lo * H  ^  L * (u * (B_hi * H))
     *    Executes ONE stacked (n_rem + K) x n_act pure GF(2^8) matvec (single cold-DRAM pass at 50+ GB/s!),
     *    ONLY K scalar kt.gf16_mul(0x0100) calls on L1D-hot strips, and ONE tiny n_rem x K pure GF(2^8) matvec!
     *    ZERO gf16_matvec calls anywhere in AS_PACK4 repair!
     */
    uint8_t act_cols[64];
    uint32_t n_act = 0u;
    for (uint32_t c = 0u; c < num_h; ++c) {
        uint16_t or_all = 0u;
        for (uint32_t ri = 0u; ri < n_rem; ++ri) {
            or_all = static_cast<uint16_t>(or_all | x_out[rem_rows[ri] * num_h + c]);
        }
        if (or_all != 0u) {
            act_cols[n_act++] = static_cast<uint8_t>(c);
        }
    }
    if (n_act == 0u) {
        for (uint32_t ri = 0u; ri < n_rem; ++ri) {
            std::memset(out_pkts[rem_rows[ri]], 0, pkt_bytes);
        }
        return LYNX_SUCCESS;
    }

    uint8_t m_stack[48 * 64]; /* [M_lo (n_rem rows) ; B_hi (k_rank rows)] */
    uint8_t m_hi[24 * 64];
    uint8_t rref[24 * 64];
    for (uint32_t ri = 0u; ri < n_rem; ++ri) {
        const uint32_t r = rem_rows[ri];
        for (uint32_t k = 0u; k < n_act; ++k) {
            const uint16_t v = x_out[r * num_h + act_cols[k]];
            m_stack[ri * n_act + k] = static_cast<uint8_t>(v & 0xFFu);
            const uint8_t hi = static_cast<uint8_t>(v >> 8u);
            m_hi[ri * n_act + k] = hi;
            rref[ri * n_act + k] = hi;
        }
    }

    /* Compute RREF basis B_hi = rref[0..k_rank-1] and pivot columns pcol[0..k_rank-1] over GF(2^8). */
    uint32_t pcol[24];
    uint32_t k_rank = 0u;
    for (uint32_t c = 0u; c < n_act && k_rank < n_rem; ++c) {
        uint32_t piv = k_rank;
        while (piv < n_rem && rref[piv * n_act + c] == 0u) {
            ++piv;
        }
        if (piv == n_rem) {
            continue;
        }
        if (piv != k_rank) {
            for (uint32_t j = c; j < n_act; ++j) {
                const uint8_t t = rref[k_rank * n_act + j];
                rref[k_rank * n_act + j] = rref[piv * n_act + j];
                rref[piv * n_act + j] = t;
            }
        }
        const uint8_t pv = rref[k_rank * n_act + c];
        if (pv != 1u) {
            const uint8_t iv = gf8_inv_s(pv);
            for (uint32_t j = c; j < n_act; ++j) {
                if (rref[k_rank * n_act + j] != 0u) {
                    rref[k_rank * n_act + j] = gf8_mul_s(rref[k_rank * n_act + j], iv);
                }
            }
        }
        for (uint32_t i = 0u; i < n_rem; ++i) {
            if (i == k_rank) {
                continue;
            }
            const uint8_t f = rref[i * n_act + c];
            if (f == 0u) {
                continue;
            }
            for (uint32_t j = c; j < n_act; ++j) {
                const uint8_t rv = rref[k_rank * n_act + j];
                if (rv != 0u) {
                    rref[i * n_act + j] = static_cast<uint8_t>(rref[i * n_act + j] ^ gf8_mul_s(f, rv));
                }
            }
        }
        pcol[k_rank++] = c;
    }

    if (k_rank == 0u) {
        /* Pure GF(2^8) recovery! */
        const uint8_t* in_a[64];
        uint8_t* out_a[24];
        for (uint32_t k = 0u; k < n_act; ++k) {
            in_a[k] = in_pkts[act_cols[k]];
        }
        for (uint32_t ri = 0u; ri < n_rem; ++ri) {
            out_a[ri] = out_pkts[rem_rows[ri]];
        }
        kt.gf8_matvec(m_stack, n_rem, n_act, in_a, out_a, pkt_bytes, false);
        return LYNX_SUCCESS;
    }

    /* Check B_hi column sparsity: when <= 75% of act_cols are non-zero in B_hi (e.g., 9/28 on LW rep1!),
     * run M_lo and compact B_hi separately to skip ~70% of zero-column GF8 multiplies! */
    uint8_t hi_cols[64];
    uint32_t n_hi_act = 0u;
    for (uint32_t k = 0u; k < n_act; ++k) {
        uint8_t or_hi = 0u;
        for (uint32_t r = 0u; r < k_rank; ++r) {
            or_hi = static_cast<uint8_t>(or_hi | rref[r * n_act + k]);
        }
        if (or_hi != 0u) {
            hi_cols[n_hi_act++] = static_cast<uint8_t>(k);
        }
    }
    const bool split_sparse_hi = (n_hi_act > 0u && n_hi_act * 4u <= n_act * 3u);

    uint8_t b_hi_compact[24 * 64];
    if (split_sparse_hi) {
        for (uint32_t r = 0u; r < k_rank; ++r) {
            for (uint32_t c = 0u; c < n_hi_act; ++c) {
                b_hi_compact[r * n_hi_act + c] = rref[r * n_act + hi_cols[c]];
            }
        }
    } else {
        for (uint32_t k = 0u; k < k_rank; ++k) {
            std::memcpy(&m_stack[(n_rem + k) * n_act], &rref[k * n_act], n_act);
        }
    }
    const uint32_t m_stack_rows = n_rem + k_rank;

    uint8_t l_mat[24 * 24];
    for (uint32_t ri = 0u; ri < n_rem; ++ri) {
        for (uint32_t k = 0u; k < k_rank; ++k) {
            l_mat[ri * k_rank + k] = m_hi[ri * n_act + pcol[k]];
        }
    }

    /* In-place kt.gf16_mul(t_buf[k], t_buf[k], 0x0100u, len) halves scratch; 4 KiB strips stay L1D-hot! */
    alignas(64) uint8_t small_t[24u * 64u];
    const std::size_t n_slots = static_cast<std::size_t>(k_rank);
    std::size_t strip_b = (pkt_bytes < 64u) ? pkt_bytes : 64u;
    uint8_t* t_base = small_t;
    static constexpr std::size_t kCands[6] = {4096u, 2048u, 1024u, 512u, 256u, 64u};
    for (std::size_t ci = 0u; ci < 6u; ++ci) {
        const std::size_t cb = kCands[ci];
        if (ws != nullptr && ws_bytes >= n_slots * cb) {
            strip_b = cb;
            t_base = ws;
            break;
        }
    }
    const std::size_t t_stride = (t_base == small_t) ? 64u : strip_b;

    const uint8_t* in_s[64];
    const uint8_t* in_hi[64];
    uint8_t* out_all[48];
    uint8_t* t_buf[24];
    const uint8_t* t_in[24];
    for (uint32_t k = 0u; k < k_rank; ++k) {
        t_buf[k] = t_base + static_cast<std::size_t>(k) * t_stride;
        t_in[k]  = t_buf[k];
        out_all[n_rem + k] = t_buf[k];
    }

    for (std::size_t off = 0u; off < pkt_bytes; off += strip_b) {
        const std::size_t rem = pkt_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        for (uint32_t k = 0u; k < n_act; ++k) {
            in_s[k] = in_pkts[act_cols[k]] + off;
        }
        for (uint32_t ri = 0u; ri < n_rem; ++ri) {
            out_all[ri] = out_pkts[rem_rows[ri]] + off;
        }
        if (split_sparse_hi) {
            kt.gf8_matvec(m_stack, n_rem, n_act, in_s, out_all, len, false);
            for (uint32_t c = 0u; c < n_hi_act; ++c) {
                in_hi[c] = in_s[hi_cols[c]];
            }
            kt.gf8_matvec(b_hi_compact, k_rank, n_hi_act, in_hi, t_buf, len, false);
        } else {
            kt.gf8_matvec(m_stack, m_stack_rows, n_act, in_s, out_all, len, false);
        }
        for (uint32_t k = 0u; k < k_rank; ++k) {
            kt.gf16_mul(t_buf[k], t_buf[k], 0x0100u, len);
        }
        kt.gf8_matvec(l_mat, n_rem, k_rank, t_in, out_all, len, true);
    }
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* FROB16 Charts (Kummer VK, Rational V0, Genuine Genus-1 ES(0,1))            */
/* ========================================================================== */

struct EcPt16 {
    uint16_t x;
    uint16_t y;
    bool     inf;
};

EcPt16 ec_ss_add(const EcPt16& p, const EcPt16& q) noexcept {
    if (p.inf) {
        return q;
    }
    if (q.inf) {
        return p;
    }
    if (p.x == q.x) {
        if ((p.y ^ q.y) == 1u) {
            return {0u, 0u, true};
        }
        const uint16_t lam = static_cast<uint16_t>(gf16_mul_s(p.x, p.x) ^ 1u);
        const uint16_t x3  = gf16_mul_s(lam, lam);
        const uint16_t y3  = static_cast<uint16_t>(gf16_mul_s(lam, static_cast<uint16_t>(p.x ^ x3)) ^ p.y ^ 1u);
        return {x3, y3, false};
    }
    const uint16_t lam = gf16_mul_s(static_cast<uint16_t>(p.y ^ q.y), gf16_inv_s(static_cast<uint16_t>(p.x ^ q.x)));
    const uint16_t x3  = static_cast<uint16_t>(gf16_mul_s(lam, lam) ^ p.x ^ q.x);
    const uint16_t y3  = static_cast<uint16_t>(gf16_mul_s(lam, static_cast<uint16_t>(p.x ^ x3)) ^ p.y ^ 1u);
    return {x3, y3, false};
}

EcPt16 ec_ss_mul(const EcPt16& p, uint32_t k) noexcept {
    EcPt16 r = {0u, 0u, true};
    EcPt16 q = p;
    while (k != 0u) {
        if ((k & 1u) != 0u) {
            r = ec_ss_add(r, q);
        }
        q = ec_ss_add(q, q);
        k >>= 1u;
    }
    return r;
}

EcPt16 ec_frob_pt(const EcPt16& p, uint32_t j) noexcept {
    if (p.inf) {
        return p;
    }
    return {gf16_frob_s(p.x, j), gf16_frob_s(p.y, j), false};
}

void eval_es_L(const EcPt16& pt, uint16_t out5[5]) noexcept {
    out5[0] = 1u;
    out5[1] = pt.x;
    out5[2] = pt.y;
    out5[3] = gf16_mul_s(pt.x, pt.x);
    out5[4] = gf16_mul_s(static_cast<uint16_t>(pt.y ^ 1u), gf16_inv_s(pt.x));
}

void make_cauchy_frob16(const uint16_t v0[9], const uint16_t u0[4], uint16_t out_chart[4][9][4]) noexcept {
    uint16_t v[4][9];
    for (uint32_t s = 0u; s < 9u; ++s) {
        v[0][s] = v0[s];
    }
    for (uint32_t g = 1u; g < 4u; ++g) {
        for (uint32_t s = 0u; s < 9u; ++s) {
            v[g][s] = gf16_frob_s(v[g - 1u][s], 1u);
        }
    }
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint16_t p0 = v[g][0];
        for (uint32_t s = 0u; s < 9u; ++s) {
            const uint16_t x = v[g][s];
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t u = u0[j];
                out_chart[g][s][j] = static_cast<uint16_t>(
                    gf16_inv_s(static_cast<uint16_t>(x ^ u)) ^
                    gf16_inv_s(static_cast<uint16_t>(p0 ^ u)));
            }
        }
    }
}

void mul_row_s5_es(const uint16_t s5[25], const EcPt16& pt, uint16_t out5[5]) noexcept {
    uint16_t ev[5];
    eval_es_L(pt, ev);
    for (uint32_t col = 0u; col < 5u; ++col) {
        uint16_t acc = 0u;
        for (uint32_t r = 0u; r < 5u; ++r) {
            acc = static_cast<uint16_t>(acc ^ gf16_mul_s(ev[r], s5[r * 5u + col]));
        }
        out5[col] = acc;
    }
}

void build_es01_chart(uint16_t out_chart[4][9][4]) noexcept {
    static const EcPt16 kP = {11u, 152u, false};
    static const EcPt16 kT = {56872u, 38965u, false};
    static const uint32_t kIdxs[9] = {0u, 1u, 47u, 16u, 38u, 2u, 43u, 32u, 25u};
    static const EcPt16 kUPts[4] = {
        { 11u, 153u, false},
        { 69u,  79u, false},
        {220u, 152u, false},
        {147u,  78u, false}
    };

    EcPt16 g_pts[4][9];
    for (uint32_t s = 0u; s < 9u; ++s) {
        g_pts[0][s] = ec_ss_add(kP, ec_ss_mul(kT, kIdxs[s]));
    }
    for (uint32_t g = 1u; g < 4u; ++g) {
        for (uint32_t s = 0u; s < 9u; ++s) {
            g_pts[g][s] = ec_frob_pt(g_pts[0][s], g);
        }
    }

    uint16_t b5[25];
    uint16_t s5[25];
    eval_es_L(g_pts[0][0], &b5[0]);
    for (uint32_t j = 0u; j < 4u; ++j) {
        eval_es_L(kUPts[j], &b5[(j + 1u) * 5u]);
    }
    (void)mat_inv_gf16(b5, s5, 5u);

    uint16_t g10[5];
    mul_row_s5_es(s5, g_pts[1][0], g10);
    const uint16_t lam0 = gf16_inv_s(g10[0]); /* == 13 */

    for (uint32_t g = 0u; g < 4u; ++g) {
        uint16_t w0[5];
        mul_row_s5_es(s5, g_pts[g][0], w0);
        const uint16_t inv_w0 = gf16_inv_s(w0[0]);
        uint16_t b0[4];
        for (uint32_t j = 0u; j < 4u; ++j) {
            b0[j] = gf16_mul_s(w0[1u + j], inv_w0);
        }
        for (uint32_t s = 0u; s < 9u; ++s) {
            uint16_t ws[5];
            mul_row_s5_es(s5, g_pts[g][s], ws);
            const uint16_t inv_ws = gf16_inv_s(ws[0]);
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t raw = static_cast<uint16_t>(gf16_mul_s(ws[1u + j], inv_ws) ^ b0[j]);
                out_chart[g][s][j] = gf16_mul_s(lam0, raw);
            }
        }
    }
}

/* ========================================================================== */
/* FROB16 Orbit Enumeration, Packing, Binary Search & C_j Transport           */
/* ========================================================================== */

uint16_t s4_rot_mask9(uint16_t m) noexcept {
    static const uint8_t kS4[9] = {0u, 2u, 3u, 4u, 1u, 6u, 7u, 8u, 5u};
    uint16_t out = 0u;
    for (uint32_t b = 0u; b < 9u; ++b) {
        if (((m >> b) & 1u) != 0u) {
            out = static_cast<uint16_t>(out | (1u << kS4[b]));
        }
    }
    return out;
}

uint64_t frob16_step_mask(uint64_t u) noexcept {
    const uint16_t m0 = static_cast<uint16_t>(u & 0x1FFu);
    const uint16_t m1 = static_cast<uint16_t>((u >> 9u) & 0x1FFu);
    const uint16_t m2 = static_cast<uint16_t>((u >> 18u) & 0x1FFu);
    const uint16_t m3 = static_cast<uint16_t>((u >> 27u) & 0x1FFu);
    const uint16_t mg = static_cast<uint16_t>((u >> 36u) & 0xFu);
    const uint64_t r3 = static_cast<uint64_t>(s4_rot_mask9(m3));
    const uint32_t mg32 = static_cast<uint32_t>(mg);
    const uint64_t rg = static_cast<uint64_t>(((mg32 << 1u) & 0xFu) | (mg32 >> 3u));
    return r3 |
           (static_cast<uint64_t>(m0) << 9u) |
           (static_cast<uint64_t>(m1) << 18u) |
           (static_cast<uint64_t>(m2) << 27u) |
           (rg << 36u);
}

uint32_t popcount16(uint16_t m) noexcept {
    uint32_t c = 0u;
    while (m != 0u) {
        m = static_cast<uint16_t>(m & (m - 1u));
        ++c;
    }
    return c;
}

void mask40_cost_tuple(uint64_t mask, uint32_t c4[4], uint32_t* out_cg) noexcept {
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint16_t gm = static_cast<uint16_t>((mask >> (9u * g)) & 0x1FFu);
        const uint32_t pc = popcount16(gm);
        c4[g] = (pc >= 2u) ? (pc - 1u) : 0u;
    }
    if (out_cg != nullptr) {
        *out_cg = popcount16(static_cast<uint16_t>((mask >> 36u) & 0xFu));
    }
}

bool c4_lex_less(const uint32_t a[4], const uint32_t b[4]) noexcept {
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (a[i] != b[i]) {
            return a[i] < b[i];
        }
    }
    return false;
}

bool c4_equal(const uint32_t a[4], const uint32_t b[4]) noexcept {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
}

bool mask40_is_valid_cost4(uint64_t mask) noexcept {
    if ((mask >> 40u) != 0u) {
        return false;
    }
    uint32_t tot = 0u;
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint16_t gm = static_cast<uint16_t>((mask >> (9u * g)) & 0x1FFu);
        const uint32_t pc = popcount16(gm);
        if (pc == 1u) {
            return false; /* Singleton groups must be peeled before reduced cost-4 lookup */
        }
        if (pc >= 2u) {
            tot += (pc - 1u);
        }
    }
    tot += popcount16(static_cast<uint16_t>((mask >> 36u) & 0xFu));
    return tot == 4u;
}

void build_chord_mat_from_mask(
    const uint16_t chart[4][9][4],
    uint64_t       mask,
    uint16_t       out_mat[16]) noexcept {
    std::memset(out_mat, 0, 16u * sizeof(uint16_t));
    uint32_t row = 0u;
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint16_t gm = static_cast<uint16_t>((mask >> (9u * g)) & 0x1FFu);
        if (gm == 0u) {
            continue;
        }
        uint32_t piv = 9u;
        for (uint32_t s = 0u; s < 9u; ++s) {
            if (((gm >> s) & 1u) != 0u) {
                if (piv == 9u) {
                    piv = s;
                } else {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        out_mat[row * 4u + j] = static_cast<uint16_t>(chart[g][s][j] ^ chart[g][piv][j]);
                    }
                    ++row;
                }
            }
        }
    }
    const uint16_t gg = static_cast<uint16_t>((mask >> 36u) & 0xFu);
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (((gg >> j) & 1u) != 0u) {
            out_mat[row * 4u + j] = 1u;
            ++row;
        }
    }
}

uint64_t read_key_5b(const uint8_t* keys_5b, uint32_t idx) noexcept {
    const uint8_t* p = keys_5b + static_cast<std::size_t>(idx) * 5u;
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8u) |
           (static_cast<uint64_t>(p[2]) << 16u) |
           (static_cast<uint64_t>(p[3]) << 24u) |
           (static_cast<uint64_t>(p[4]) << 32u);
}

void write_key_5b(uint8_t* keys_5b, uint32_t idx, uint64_t val) noexcept {
    uint8_t* p = keys_5b + static_cast<std::size_t>(idx) * 5u;
    p[0] = static_cast<uint8_t>(val & 0xFFu);
    p[1] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((val >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((val >> 24u) & 0xFFu);
    p[4] = static_cast<uint8_t>((val >> 32u) & 0xFFu);
}

/* Enumerate combinations C(n, k) as bitmasks in exact Python itertools.combinations lexicographical order */
uint32_t gen_comb_masks(uint32_t n, uint32_t k, uint16_t* out) noexcept {
    uint32_t cnt = 0u;
    uint32_t idx[6];
    for (uint32_t i = 0u; i < k; ++i) {
        idx[i] = i;
    }
    for (;;) {
        uint16_t m = 0u;
        for (uint32_t i = 0u; i < k; ++i) {
            m = static_cast<uint16_t>(m | (1u << idx[i]));
        }
        out[cnt++] = m;
        int pos = static_cast<int>(k) - 1;
        while (pos >= 0 && idx[pos] == n - k + static_cast<uint32_t>(pos)) {
            --pos;
        }
        if (pos < 0) {
            break;
        }
        ++idx[pos];
        for (uint32_t j = static_cast<uint32_t>(pos) + 1u; j < k; ++j) {
            idx[j] = idx[j - 1u] + 1u;
        }
    }
    return cnt;
}

/* Non-template 5-pass 8-bit LSD radix sort of `perm[0..n-1]` by 40-bit `keys[perm[i]]`. */
void radix_sort_perm_40bit(
    const uint64_t* keys,
    uint32_t*       perm_a,
    uint32_t*       perm_b,
    uint32_t        n) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        perm_a[i] = i;
    }
    uint32_t* src = perm_a;
    uint32_t* dst = perm_b;
    uint32_t counts[256];
    for (uint32_t shift = 0u; shift < 40u; shift += 8u) {
        std::memset(counts, 0, sizeof(counts));
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t bucket = static_cast<uint32_t>((keys[src[i]] >> shift) & 0xFFu);
            ++counts[bucket];
        }
        uint32_t off = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint32_t c = counts[b];
            counts[b] = off;
            off += c;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t id = src[i];
            const uint32_t bucket = static_cast<uint32_t>((keys[id] >> shift) & 0xFFu);
            dst[counts[bucket]++] = id;
        }
        uint32_t* tmp = src;
        src = dst;
        dst = tmp;
    }
    /* After 5 passes (odd), sorted permutation is in perm_b; copy back to perm_a */
    if (src != perm_a) {
        std::memcpy(perm_a, src, static_cast<std::size_t>(n) * sizeof(uint32_t));
    }
}

struct Frob16RowTag {
    bool     is_glob;
    uint32_t g;
    uint32_t s;
    uint32_t piv;
};

void extract_frob16_rows(uint64_t m, Frob16RowTag out[4]) noexcept {
    uint32_t row = 0u;
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint16_t gm = static_cast<uint16_t>((m >> (9u * g)) & 0x1FFu);
        if (gm == 0u) {
            continue;
        }
        uint32_t piv = 9u;
        for (uint32_t s = 0u; s < 9u; ++s) {
            if (((gm >> s) & 1u) != 0u) {
                if (piv == 9u) {
                    piv = s;
                } else {
                    out[row++] = {false, g, s, piv};
                }
            }
        }
    }
    const uint16_t gg = static_cast<uint16_t>((m >> 36u) & 0xFu);
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (((gg >> j) & 1u) != 0u) {
            out[row++] = {true, j, 0u, 0u};
        }
    }
}

/* ========================================================================== */
/* Transpose D32 / A32 / D64 / A64 Algebraic Builders & Solvers               */
/* ========================================================================== */

void moore_col_u32(uint32_t bits, uint32_t h, uint32_t a_cls, uint32_t beta, uint32_t* out_col) noexcept {
    uint32_t acc_a = 1u;
    uint32_t cur_b = beta;
    if (bits == 16u) {
        for (uint32_t j = 0u; j < h; ++j) {
            out_col[j] = gf16_mul_s(static_cast<uint16_t>(acc_a), static_cast<uint16_t>(cur_b));
            const uint32_t exp_a = 1u << (4u * j);
            acc_a = gf16_mul_s(static_cast<uint16_t>(acc_a), gf16_pow_s(static_cast<uint16_t>(a_cls), exp_a));
            cur_b = gf16_pow_s(static_cast<uint16_t>(cur_b), 16u);
        }
    } else {
        for (uint32_t j = 0u; j < h; ++j) {
            out_col[j] = gf32_mul_s(acc_a, cur_b);
            uint32_t ap = a_cls;
            for (uint32_t sq = 0u; sq < 4u * j; ++sq) {
                ap = gf32_mul_s(ap, ap);
            }
            acc_a = gf32_mul_s(acc_a, ap);
            for (uint32_t sq = 0u; sq < 4u; ++sq) {
                cur_b = gf32_mul_s(cur_b, cur_b);
            }
        }
    }
}

uint32_t base_mul_u32(uint32_t bits, uint32_t a, uint32_t b) noexcept {
    if (bits == 16u) {
        return gf16_mul_s(static_cast<uint16_t>(a), static_cast<uint16_t>(b));
    }
    return gf32_mul_s(a, b);
}

uint32_t base_inv_u32(uint32_t bits, uint32_t a) noexcept {
    if (bits == 16u) {
        return gf16_inv_s(static_cast<uint16_t>(a));
    }
    return gf32_inv_s(a);
}

void init_transpose_plan(LrcPlan* plan, bool is_all_sym, uint32_t h) noexcept {
    const uint32_t bits = (h == 4u) ? 16u : 32u;
    const uint32_t k    = (h == 4u) ? 32u : 64u;
    const uint32_t l    = h;
    const uint32_t r    = h;

    plan->k               = k;
    plan->l               = l;
    plan->r               = r;
    plan->n               = k + l + r;
    plan->alpha           = h;
    plan->symbol_bytes    = (h == 4u) ? 8u : 32u;
    plan->base_field_bits = bits;
    plan->distance        = r + 2u;
    plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                            LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;
    plan->same_offset     = 0u;
    plan->is_all_symbol   = is_all_sym ? 1u : 0u;

    for (uint32_t i = 0u; i < h; ++i) {
        plan->pkt_phys_order[i] = i;
        plan->pkt_to_phys[i]    = i;
    }

    if (!is_all_sym) {
        for (uint32_t g = 0u; g < l; ++g) {
            plan->group_sizes[g]  = 8u;
            plan->group_starts[g] = g * 8u;
        }
    } else {
        /* All-symbol A32: group 0 has 5 data + 4 globals + 1 local = 10; groups 1..3 have 9 data + 1 local = 10.
         * All-symbol A64: group 0 has 1 data + 8 globals + 1 local = 10; groups 1..7 have 9 data + 1 local = 10. */
        plan->group_sizes[0]  = 9u - h;
        plan->group_starts[0] = 0u;
        uint32_t acc = plan->group_sizes[0];
        for (uint32_t g = 1u; g < l; ++g) {
            plan->group_sizes[g]  = 9u;
            plan->group_starts[g] = acc;
            acc += 9u;
        }
    }

    static const uint32_t kB8[8] = {
        1u, 18u, 256u, 4608u,
        1u << 16u, 18u << 16u, 256u << 16u, 4608u << 16u
    };

    uint32_t s_rows[9][8];
    std::memset(s_rows, 0, sizeof(s_rows));
    const uint32_t n_g = is_all_sym ? 10u : 9u;
    const uint32_t num_s = n_g - 1u;

    if (!is_all_sym) {
        if (h == 4u) {
            static const uint32_t kD32S[8][4] = {
                {  1u,   0u,  0u,   0u},
                {  0u,   1u,  0u,   0u},
                {  0u,   0u,  1u,   0u},
                {  0u,   0u,  0u,   1u},
                {  1u,   1u,  1u, 152u},
                {  1u, 152u, 78u,   1u},
                {152u,   1u, 68u,   1u},
                { 78u,  68u,  1u,   1u}
            };
            for (uint32_t s = 0u; s < 8u; ++s) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    s_rows[s][j] = kD32S[s][j];
                }
            }
        } else {
            for (uint32_t s = 0u; s < 8u; ++s) {
                s_rows[s][s] = 1u;
            }
        }
    } else {
        if (h == 4u) {
            static const uint32_t kA32Extra[5][4] = {
                {  1u,   1u, 146u, 215u},
                { 68u,   1u, 215u,   1u},
                {  1u, 215u,   1u,  68u},
                {215u, 146u,   1u,   1u},
                { 78u, 147u,  10u,   1u}
            };
            for (uint32_t s = 0u; s < 4u; ++s) {
                s_rows[s][s] = 1u;
            }
            for (uint32_t s = 0u; s < 5u; ++s) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    s_rows[4u + s][j] = kA32Extra[s][j];
                }
            }
        } else {
            for (uint32_t s = 0u; s < 8u; ++s) {
                s_rows[s][s] = 1u;
            }
            for (uint32_t j = 0u; j < 8u; ++j) {
                s_rows[8][j] = 1u;
            }
        }
    }

    uint32_t raw_cols[8][10][8];
    std::memset(raw_cols, 0, sizeof(raw_cols));
    std::memset(plan->tr_raw_b, 0, sizeof(plan->tr_raw_b));

    for (uint32_t g = 0u; g < l; ++g) {
        const uint32_t a_cls = gf8_pow_s(152u, is_all_sym ? g : (1u + g));
        for (uint32_t s = 0u; s < num_s; ++s) {
            uint32_t beta = 0u;
            for (uint32_t j = 0u; j < h; ++j) {
                if (s_rows[s][j] != 0u) {
                    beta ^= base_mul_u32(bits, s_rows[s][j], kB8[j]);
                }
            }
            plan->tr_raw_b[g][s + 1u] = beta;
            moore_col_u32(bits, h, a_cls, beta, raw_cols[g][s + 1u]);
        }
    }

    uint32_t w_mat[64];
    uint32_t w_inv[64];
    std::memset(w_mat, 0, sizeof(w_mat));
    std::memset(w_inv, 0, sizeof(w_inv));
    if (!is_all_sym) {
        for (uint32_t c = 0u; c < h; ++c) {
            uint32_t col[8];
            moore_col_u32(bits, h, 1u, kB8[c], col);
            for (uint32_t row = 0u; row < h; ++row) {
                w_mat[row * h + c] = col[row];
            }
        }
    } else {
        for (uint32_t c = 0u; c < h; ++c) {
            for (uint32_t row = 0u; row < h; ++row) {
                w_mat[row * h + c] = raw_cols[0][1u + c][row];
            }
        }
    }
    if (bits == 16u) {
        uint16_t w16[16], wi16[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            w16[i] = static_cast<uint16_t>(w_mat[i]);
        }
        (void)mat_inv_gf16(w16, wi16, 4u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            w_inv[i] = wi16[i];
        }
    } else {
        uint32_t w32[64];
        std::memcpy(w32, w_mat, 64u * sizeof(uint32_t));
        (void)mat_inv_gf32(w32, w_inv, 8u);
    }

    for (uint32_t j = 0u; j < h; ++j) {
        plan->tr_d_row[j] = w_mat[j]; /* W[0][j] */
    }

    std::memset(plan->c32, 0, sizeof(plan->c32));
    std::memset(plan->tr_A_cols, 0, sizeof(plan->tr_A_cols));
    for (uint32_t g = 0u; g < l; ++g) {
        for (uint32_t s = 1u; s < n_g; ++s) {
            uint32_t norm_col[8];
            for (uint32_t row = 0u; row < h; ++row) {
                uint32_t acc = 0u;
                for (uint32_t kk = 0u; kk < h; ++kk) {
                    acc ^= base_mul_u32(bits, w_inv[row * h + kk], raw_cols[g][s][kk]);
                }
                norm_col[row] = acc;
                plan->tr_A_cols[g][s][row] = base_mul_u32(bits, plan->tr_d_row[row], acc);
            }
            const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
            if (ext_nd < plan->k) {
                for (uint32_t j = 0u; j < h; ++j) {
                    plan->c32[j][ext_nd] = norm_col[j];
                }
            }
        }
    }
}

void bulk_tr_mul_z_add(
    const LrcPlan*     plan,
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           scale,
    std::size_t        pkt_bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b,
    uint8_t*           tmp_c) noexcept {
    if (scale == 0u) {
        return;
    }
    if (plan->base_field_bits == 16u) {
        bulk_gf64_mul_z_add(kt, dst, src, static_cast<uint16_t>(scale), pkt_bytes, tmp_a);
    } else {
        bulk_gf256_mul_z_add(kt, dst, src, scale, pkt_bytes, tmp_a, tmp_b, tmp_c);
    }
}

LYNX_NOINLINE void encode_transpose_stripe_pkts(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_pkt_ptrs,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes,
    std::size_t           out_pkt_stride = 0u) noexcept {
    const uint32_t h        = plan->r;
    const uint32_t n_g      = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const uint32_t g_start  = (plan->is_all_symbol != 0u) ? 1u : 0u;
    const bool is_all_sym   = (plan->is_all_symbol != 0u);
    const std::size_t pkt_b = shard_bytes / h;
    const std::size_t o_stride = (out_pkt_stride != 0u) ? out_pkt_stride : pkt_b;

    /* Hoist invariant matrices & field inverses ONCE outside the strip loop! */
    uint32_t dj_inv[8];
    for (uint32_t j = 0u; j < h; ++j) {
        dj_inv[j] = base_inv_u32(plan->base_field_bits, plan->tr_d_row[j]);
    }
    uint16_t inv1z_m16[16];
    uint32_t inv1z_m32[64];
    if (is_all_sym) {
        if (plan->base_field_bits == 16u) {
            gf64_elem_to_mat16(gf64_inv(gf64_add(gf64_one(), gf64_z())), inv1z_m16);
        } else {
            gf256_elem_to_mat32(gf256_inv(gf256_add(gf256_one(), gf256_z())), inv1z_m32);
        }
    }

    uint32_t grp_nd[8][9];
    uint32_t grp_cnt[8];
    std::memset(grp_cnt, 0, sizeof(grp_cnt));
    for (uint32_t g = g_start; g < h; ++g) {
        uint32_t cnt = 0u;
        for (uint32_t s = 1u; s < n_g; ++s) {
            grp_nd[g][cnt++] = group_slot_to_ext(plan, g, s);
        }
        grp_cnt[g] = cnt;
    }

    /*
     * Single-pass L2-hot Moore-Butterfly strip loop:
     *   - D32/A32: 8 KiB (or 4 KiB) strips fit eo16[16] inside exact LRC_OP_ENCODE ws (21 * p_stride)!
     *   - D64/A64: 4 KiB strips keep 64*4K l_mat + 64*4K inputs = 512 KiB 100% L2-hot!
     *   - Uses local_parities[0..h-1] + pkt_off as q_tmp BEFORE writing local XORs (guaranteed disjoint!).
     */
    const std::size_t ws_cap = ws_bytes;
    std::size_t strip_b = 4096u;
    if (plan->base_field_bits == 16u) {
        if (pkt_b >= 16384u && ws_cap >= 32u * 8192u) {
            strip_b = 8192u;
        } else {
            strip_b = 4096u;
        }
    }
    const std::size_t s_stride = round_up_64((pkt_b < strip_b) ? pkt_b : strip_b);
    const bool use_eo16 = (plan->base_field_bits == 16u && ws_cap >= 32u * s_stride);
    uint8_t* l_mat = ws;
    uint8_t* s1    = l_mat + static_cast<std::size_t>(h * h) * s_stride;
    uint8_t* s2    = s1 + s_stride;
    uint8_t* tmp_a = s2 + s_stride;
    uint8_t* tmp_b = tmp_a + s_stride;
    uint8_t* tmp_c = tmp_b + s_stride;
    uint8_t* eo16_buf[16] = {};
    if (use_eo16) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            eo16_buf[i] = s1 + static_cast<std::size_t>(i) * s_stride;
        }
    }
    uint8_t* const* eo16 = use_eo16 ? eo16_buf : nullptr;

    for (std::size_t off = 0u; off < pkt_b; off += strip_b) {
        const std::size_t rem = pkt_b - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        /* 1. Per packet t = 0..h-1: Moore-Butterfly ord_P[0..h-1][t] + L_mat[g_start..h-1][t] + local XORs! */
        for (uint32_t t = 0u; t < h; ++t) {
            const std::size_t pkt_off = static_cast<std::size_t>(t) * o_stride + off;
            const uint8_t* in_d[64];
            for (uint32_t d = 0u; d < plan->k; ++d) {
                in_d[d] = data_pkt_ptrs[d * h + t] + off;
            }
            if (plan->base_field_bits == 16u) {
                const uint8_t* grp_ptrs[4][9] = {};
                if (!is_all_sym) {
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            grp_ptrs[g][i] = in_d[8u * g + i];
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < 5u; ++i) {
                        grp_ptrs[0][4u + i] = in_d[i];
                    }
                    for (uint32_t g = 1u; g < 4u; ++g) {
                        for (uint32_t i = 0u; i < 9u; ++i) {
                            grp_ptrs[g][i] = in_d[5u + (g - 1u) * 9u + i];
                        }
                    }
                }
                uint8_t* out_p4[4];
                uint8_t* q_hi4[4];
                uint8_t* out_l4[4];
                for (uint32_t j = 0u; j < 4u; ++j) {
                    out_p4[j] = global_parities[j] + pkt_off;
                    q_hi4[j]  = local_parities[j] + pkt_off;
                    out_l4[j] = (j >= g_start) ? (l_mat + static_cast<std::size_t>(j * 4u + t) * s_stride) : nullptr;
                }
                uint8_t* eo4[4] = {s1, s2, tmp_a, tmp_b};
                moore32_group_eval_strip(kt, is_all_sym, grp_ptrs, out_p4, out_l4, q_hi4, eo4, eo16, len);
            } else {
                Moore64Term terms[64];
                if (!is_all_sym) {
                    for (uint32_t d = 0u; d < 64u; ++d) {
                        terms[d] = {in_d[d], static_cast<uint8_t>(d >> 3u), static_cast<uint8_t>(d & 7u)};
                    }
                } else {
                    terms[0] = {in_d[0], 0u, 8u};
                    for (uint32_t g = 1u; g < 8u; ++g) {
                        for (uint32_t i = 0u; i < 9u; ++i) {
                            const uint32_t d = 1u + (g - 1u) * 9u + i;
                            terms[d] = {in_d[d], static_cast<uint8_t>(g), static_cast<uint8_t>(i)};
                        }
                    }
                }
                uint8_t* out_p8[8];
                uint8_t* q_tmp8[8];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    out_p8[j] = global_parities[j] + pkt_off;
                    q_tmp8[j] = local_parities[j] + pkt_off;
                }
                uint8_t* tmp2[2] = {tmp_a, tmp_b};
                moore64_eval_all8_strip(kt, is_all_sym, true, terms, 64u, out_p8, q_tmp8, tmp2, len);
                uint8_t* tmp3[3] = {s1, s2, tmp_a};
                for (uint32_t g = g_start; g < 8u; ++g) {
                    const uint8_t* slot_ptrs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
                    for (uint32_t i = 0u; i < grp_cnt[g]; ++i) {
                        slot_ptrs[i] = in_d[grp_nd[g][i]];
                    }
                    uint8_t* l_out = l_mat + static_cast<std::size_t>(g * 8u + t) * s_stride;
                    fast_gf32_tr_rawb_strip(kt, is_all_sym, true, slot_ptrs, l_out, tmp3, len);
                }
            }
            for (uint32_t g = g_start; g < h; ++g) {
                const uint8_t* lsrcs[9];
                for (uint32_t i = 0u; i < grp_cnt[g]; ++i) {
                    lsrcs[i] = in_d[grp_nd[g][i]];
                }
                kt.xor_multi_region(local_parities[g] + pkt_off, lsrcs, grp_cnt[g], len, false);
            }
        }

        /* 2. All-symbol A32/A64: compute L_mat[0][1..h-1] and L_mat[0][0] in L2! */
        if (plan->is_all_symbol != 0u) {
            for (uint32_t t = 1u; t < h; ++t) {
                uint8_t* l0t = l_mat + static_cast<std::size_t>(t) * s_stride;
                const uint8_t* x1[8];
                const uint8_t* x2[8];
                for (uint32_t g = 1u; g < h; ++g) {
                    x1[g - 1u] = l_mat + static_cast<std::size_t>(g * h + t) * s_stride;
                }
                kt.xor_multi_region(l0t, x1, h - 1u, len, false);
                for (uint32_t j = 0u; j < h; ++j) {
                    x2[j] = l_mat + static_cast<std::size_t>(t * h + j) * s_stride;
                }
                kt.xor_multi_region(s2, x2, h, len, false);
                bulk_tr_mul_z_add(plan, kt, l0t, s2, 1u, len, tmp_a, tmp_b, tmp_c);
            }
            const uint8_t* x1[8];
            const uint8_t* x2[8];
            for (uint32_t g = 1u; g < h; ++g) {
                x1[g - 1u] = l_mat + static_cast<std::size_t>(g * h) * s_stride;
            }
            kt.xor_multi_region(s1, x1, h - 1u, len, false);
            for (uint32_t j = 1u; j < h; ++j) {
                x2[j - 1u] = l_mat + static_cast<std::size_t>(j) * s_stride;
            }
            kt.xor_multi_region(s2, x2, h - 1u, len, false);
            bulk_tr_mul_z_add(plan, kt, s1, s2, 1u, len, tmp_a, tmp_b, tmp_c);
            if (plan->base_field_bits == 16u) {
                bulk_gf64_mul_mat16(kt, l_mat, s1, inv1z_m16, len, false);
            } else {
                bulk_gf256_mul_mat32(kt, l_mat, s1, inv1z_m32, len, false);
            }
        }

        /* 3. Finalize globals: P[j][t] ^= (d_row[j]^{-1} * z) * L_mat[t][j] */
        for (uint32_t j = 0u; j < h; ++j) {
            for (uint32_t t = 0u; t < h; ++t) {
                bulk_tr_mul_z_add(
                    plan, kt,
                    global_parities[j] + static_cast<std::size_t>(t) * o_stride + off,
                    l_mat + static_cast<std::size_t>(t * h + j) * s_stride,
                    dj_inv[j], len, tmp_a, tmp_b, tmp_c);
            }
        }

        /* 4. All-symbol A32/A64: compute L_0 while global_parities[0..h-1] + off are still L2-hot! */
        if (plan->is_all_symbol != 0u) {
            for (uint32_t t = 0u; t < h; ++t) {
                const std::size_t pkt_off = static_cast<std::size_t>(t) * o_stride + off;
                const uint8_t* l0_srcs[9];
                for (uint32_t s = 1u; s < n_g; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, 0u, s);
                    l0_srcs[s - 1u] = (ext_nd < plan->k)
                        ? (data_pkt_ptrs[ext_nd * h + t] + off)
                        : (global_parities[ext_nd - (plan->k + plan->l)] + pkt_off);
                }
                kt.xor_multi_region(local_parities[0] + pkt_off, l0_srcs, n_g - 1u, len, false);
            }
        }
    }
}

void encode_transpose_stripe(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    const uint32_t h        = plan->r;
    const std::size_t pkt_b = shard_bytes / h;
    const uint8_t* data_pkts[64 * 8];
    for (uint32_t d = 0u; d < plan->k; ++d) {
        for (uint32_t t = 0u; t < h; ++t) {
            data_pkts[d * h + t] = data_shards[d] + static_cast<std::size_t>(t) * pkt_b;
        }
    }
    encode_transpose_stripe_pkts(plan, kt, data_pkts, local_parities, global_parities, shard_bytes, ws, ws_bytes);
}

/* Exact check of all local + h^2 global equations on D32/A32/D64/A64 */
LynxResult verify_transpose_stripe(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           in_pkt_stride = 0u) noexcept {
    const uint32_t h           = plan->r;
    const uint32_t n_g         = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const std::size_t pkt_b    = shard_bytes / h;
    const std::size_t i_stride = (in_pkt_stride != 0u) ? in_pkt_stride : pkt_b;
    const std::size_t stride   = round_up_64(pkt_b);

    uint8_t* acc_buf = ws;
    uint8_t* rhs_buf = ws + stride;
    uint8_t* tmp_a   = ws + 2u * stride;
    uint8_t* tmp_b   = ws + 3u * stride;
    uint8_t* tmp_c   = ws + 4u * stride;

    /* 1. Check all l local XOR parities via fused xor_multi_region (strided-packet safe!) */
    uint8_t* loc_buf = ws;
    for (uint32_t g = 0u; g < h; ++g) {
        for (uint32_t t = 0u; t < h; ++t) {
            const std::size_t poff = static_cast<std::size_t>(t) * i_stride;
            const uint8_t* lsrcs[10];
            lsrcs[0] = all_shards[plan->k + g] + poff;
            for (uint32_t s = 1u; s < n_g; ++s) {
                lsrcs[s] = all_shards[group_slot_to_ext(plan, g, s)] + poff;
            }
            kt.xor_multi_region(loc_buf, lsrcs, n_g, pkt_b, false);
            uint8_t diff = 0u;
            for (std::size_t b = 0u; b < pkt_b; ++b) {
                diff = static_cast<uint8_t>(diff | loc_buf[b]);
            }
            if (diff != 0u) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }

    /* 2. Check all h^2 global equations: t-outer batched h-row matvec (reads each shard 1x instead of h times!). */
    const std::size_t ws_cap = (round_up_64(shard_bytes) > 5u * stride) ? round_up_64(shard_bytes) : (5u * stride);
    if (pkt_b >= 4096u && ws_cap >= static_cast<std::size_t>(h + 4u) * 4096u) {
        /* Build single shared h x n_a coefficient matrix (identical for every packet t!). */
        uint8_t  a_ext[80];
        uint16_t a_m16[4 * 40];
        uint32_t a_m32[8 * 80];
        uint32_t n_a = 0u;
        if (plan->is_all_symbol == 0u) {
            for (uint32_t j = 0u; j < h; ++j) {
                a_ext[n_a] = static_cast<uint8_t>(plan->k + plan->l + j);
                for (uint32_t r = 0u; r < h; ++r) {
                    const uint32_t v = (r == j) ? plan->tr_d_row[j] : 0u;
                    if (plan->base_field_bits == 16u) {
                        a_m16[r * 40u + n_a] = static_cast<uint16_t>(v);
                    } else {
                        a_m32[r * 80u + n_a] = v;
                    }
                }
                ++n_a;
            }
        }
        for (uint32_t g = 0u; g < h; ++g) {
            for (uint32_t s = 1u; s < n_g; ++s) {
                uint32_t any = 0u;
                for (uint32_t j = 0u; j < h; ++j) {
                    any |= plan->tr_A_cols[g][s][j];
                }
                if (any == 0u) {
                    continue;
                }
                a_ext[n_a] = static_cast<uint8_t>(group_slot_to_ext(plan, g, s));
                for (uint32_t j = 0u; j < h; ++j) {
                    if (plan->base_field_bits == 16u) {
                        a_m16[j * 40u + n_a] = static_cast<uint16_t>(plan->tr_A_cols[g][s][j]);
                    } else {
                        a_m32[j * 80u + n_a] = plan->tr_A_cols[g][s][j];
                    }
                }
                ++n_a;
            }
        }
        if (plan->base_field_bits == 16u) {
            for (uint32_t j = 1u; j < h; ++j) {
                std::memmove(&a_m16[j * n_a], &a_m16[j * 40u], static_cast<std::size_t>(n_a) * sizeof(uint16_t));
            }
        } else {
            for (uint32_t j = 1u; j < h; ++j) {
                std::memmove(&a_m32[j * n_a], &a_m32[j * 80u], static_cast<std::size_t>(n_a) * sizeof(uint32_t));
            }
        }

        const std::size_t v_strip = 4096u;
        uint8_t* acc_h[8];
        for (uint32_t j = 0u; j < h; ++j) {
            acc_h[j] = ws + static_cast<std::size_t>(j) * v_strip;
        }
        uint8_t* vrhs = ws + static_cast<std::size_t>(h) * v_strip;
        uint8_t* vta  = vrhs + v_strip;
        uint8_t* vtb  = vta + v_strip;
        uint8_t* vtc  = vtb + v_strip;

        for (uint32_t t = 0u; t < h; ++t) {
            uint8_t  b_ext[9];
            uint16_t b_c16[9];
            uint32_t b_c32[9];
            uint32_t bcnt = 0u;
            for (uint32_t s = 1u; s < n_g; ++s) {
                const uint32_t bc = plan->tr_raw_b[t][s];
                if (bc != 0u) {
                    b_ext[bcnt] = static_cast<uint8_t>(group_slot_to_ext(plan, t, s));
                    b_c16[bcnt] = static_cast<uint16_t>(bc);
                    b_c32[bcnt] = bc;
                    ++bcnt;
                }
            }
            for (std::size_t off = 0u; off < pkt_b; off += v_strip) {
                const std::size_t rem = pkt_b - off;
                const std::size_t len = (rem < v_strip) ? rem : v_strip;
                const uint8_t* a_in[80];
                for (uint32_t c = 0u; c < n_a; ++c) {
                    a_in[c] = all_shards[a_ext[c]] + static_cast<std::size_t>(t) * i_stride + off;
                }
                if (plan->base_field_bits == 16u) {
                    kt.gf16_matvec(a_m16, h, n_a, a_in, acc_h, len, false);
                } else {
                    bulk_gf256_scale_matvec(kt, a_m32, h, n_a, a_in, acc_h, len, false);
                }
                uint8_t diff = 0u;
                for (uint32_t j = 0u; j < h; ++j) {
                    if (bcnt > 0u) {
                        const uint8_t* b_in[9];
                        for (uint32_t c = 0u; c < bcnt; ++c) {
                            b_in[c] = all_shards[b_ext[c]] + static_cast<std::size_t>(j) * i_stride + off;
                        }
                        if (plan->base_field_bits == 16u) {
                            kt.gf16_lincomb(vrhs, b_in, b_c16, bcnt, len, false);
                        } else {
                            bulk_gf256_scale_matvec(kt, b_c32, 1u, bcnt, b_in, &vrhs, len, false);
                        }
                        bulk_tr_mul_z_add(plan, kt, acc_h[j], vrhs, 1u, len, vta, vtb, vtc);
                    }
                    const uint8_t* chk = acc_h[j];
                    for (std::size_t b = 0u; b < len; ++b) {
                        diff = static_cast<uint8_t>(diff | chk[b]);
                    }
                }
                if (diff != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
        return LYNX_SUCCESS;
    }

    for (uint32_t j = 0u; j < h; ++j) {
        for (uint32_t t = 0u; t < h; ++t) {
            const uint8_t* a_in[80];
            uint16_t a_c16[80];
            uint32_t a_c32[80];
            uint32_t acnt = 0u;
            if (plan->is_all_symbol == 0u) {
                a_in[acnt]  = all_shards[plan->k + plan->l + j] + static_cast<std::size_t>(t) * i_stride;
                a_c16[acnt] = static_cast<uint16_t>(plan->tr_d_row[j]);
                a_c32[acnt] = plan->tr_d_row[j];
                ++acnt;
            }
            for (uint32_t g = 0u; g < h; ++g) {
                for (uint32_t s = 1u; s < n_g; ++s) {
                    const uint32_t ac = plan->tr_A_cols[g][s][j];
                    if (ac != 0u) {
                        const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                        a_in[acnt]  = all_shards[ext_nd] + static_cast<std::size_t>(t) * i_stride;
                        a_c16[acnt] = static_cast<uint16_t>(ac);
                        a_c32[acnt] = ac;
                        ++acnt;
                    }
                }
            }
            const uint8_t* b_in[9];
            uint16_t b_c16[9];
            uint32_t b_c32[9];
            uint32_t bcnt = 0u;
            for (uint32_t s = 1u; s < n_g; ++s) {
                const uint32_t bc = plan->tr_raw_b[t][s];
                if (bc != 0u) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, t, s);
                    b_in[bcnt]  = all_shards[ext_nd] + static_cast<std::size_t>(j) * i_stride;
                    b_c16[bcnt] = static_cast<uint16_t>(bc);
                    b_c32[bcnt] = bc;
                    ++bcnt;
                }
            }
            if (plan->base_field_bits == 16u) {
                kt.gf16_lincomb(acc_buf, a_in, a_c16, acnt, pkt_b, false);
                kt.gf16_lincomb(rhs_buf, b_in, b_c16, bcnt, pkt_b, false);
            } else {
                bulk_gf256_scale_matvec(kt, a_c32, 1u, acnt, a_in, &acc_buf, pkt_b, false);
                bulk_gf256_scale_matvec(kt, b_c32, 1u, bcnt, b_in, &rhs_buf, pkt_b, false);
            }
            bulk_tr_mul_z_add(plan, kt, acc_buf, rhs_buf, 1u, pkt_b, tmp_a, tmp_b, tmp_c);
            uint8_t diff = 0u;
            for (std::size_t b = 0u; b < pkt_b; ++b) {
                diff = static_cast<uint8_t>(diff | acc_buf[b]);
            }
            if (diff != 0u) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

/* Helper to classify Transpose recovery:
 * Returns:
 *   0 = unrecoverable (or invalid input; caller validates bounds before calling)
 *   1 = pure local peeling (or standalone single global recompute)
 *   2 = fast same-group pair (14S/14.75S/15S/15.875S)
 *   3 = general multi-loss transpose system */
uint32_t classify_transpose_repair(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    uint32_t*       out_tg,
    uint32_t*       out_sa,
    uint32_t*       out_sb) noexcept {
    const uint32_t h = plan->r;
    if (erased_nodes == nullptr || erased_count == 0u || erased_count > plan->l + plan->r) {
        return 0u;
    }
    bool seen[80];
    std::memset(seen, 0, sizeof(seen));
    uint32_t grp_cnt[8];
    uint32_t grp_slots[8][10];
    std::memset(grp_cnt, 0, sizeof(grp_cnt));
    uint32_t stand_glob = 0u;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || seen[nd]) {
            return 0u;
        }
        seen[nd] = true;
        const uint32_t g  = node_group_of(plan, nd);
        if (g < h) {
            if (grp_cnt[g] >= 10u) {
                return 0u;
            }
            grp_slots[g][grp_cnt[g]++] = node_local_slot_of(plan, nd);
        } else {
            ++stand_glob;
        }
    }
    uint32_t excess = stand_glob;
    uint32_t multi_g = 0u;
    uint32_t last_mg = 0u;
    for (uint32_t g = 0u; g < h; ++g) {
        if (grp_cnt[g] >= 2u) {
            excess += (grp_cnt[g] - 1u);
            ++multi_g;
            last_mg = g;
        }
    }
    if (excess > h) {
        return 0u;
    }
    if (excess == 0u) {
        return 1u; /* Every group has <= 1 erasure -> pure local XOR peeling */
    }
    if (erased_count == 1u && stand_glob == 1u) {
        return 1u; /* Single standalone global on D32/D64 */
    }
    if (erased_count == 2u && stand_glob == 0u && multi_g == 1u && grp_cnt[last_mg] == 2u) {
        uint32_t a = grp_slots[last_mg][0];
        uint32_t b = grp_slots[last_mg][1];
        if (a > b) {
            const uint32_t t = a; a = b; b = t;
        }
        if (out_tg != nullptr) { *out_tg = last_mg; }
        if (out_sa != nullptr) { *out_sa = a; }
        if (out_sb != nullptr) { *out_sb = b; }
        return 2u;
    }
    return 3u;
}

bool classify_l4_double_loss(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    uint32_t        out_mg[8],
    uint32_t        out_piv[8],
    uint32_t        out_unk[8],
    uint32_t*       out_b) noexcept {
    const uint32_t h = plan->r;
    if (erased_nodes == nullptr || erased_count < 4u || (erased_count & 1u) != 0u ||
        erased_count >= 2u * h) {
        return false;
    }
    bool seen[80] = {};
    uint32_t grp_cnt[8] = {};
    uint32_t grp_s[8][2] = {};
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || seen[nd]) {
            return false;
        }
        seen[nd] = true;
        const uint32_t g = node_group_of(plan, nd);
        if (g >= h || grp_cnt[g] >= 2u) {
            return false;
        }
        grp_s[g][grp_cnt[g]++] = node_local_slot_of(plan, nd);
    }
    uint32_t b = 0u;
    for (uint32_t g = 0u; g < h; ++g) {
        if (grp_cnt[g] == 0u) {
            continue;
        }
        if (grp_cnt[g] != 2u) {
            return false;
        }
        uint32_t s0 = grp_s[g][0];
        uint32_t s1 = grp_s[g][1];
        if (s0 > s1) {
            const uint32_t t = s0;
            s0 = s1;
            s1 = t;
        }
        out_mg[b]  = g;
        out_piv[b] = s0;
        out_unk[b] = s1;
        ++b;
    }
    if (b < 2u || b >= h) {
        return false;
    }
    *out_b = b;
    return true;
}

LynxResult plan_repair_transpose(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept {
    if (erased_nodes == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_count > plan->n) {
        return LYNX_UNCORRECTABLE;
    }
    const uint32_t h   = plan->r;
    const uint32_t n_g = (plan->is_all_symbol != 0u) ? 10u : 9u;
    bool is_erased[80];
    std::memset(is_erased, 0, sizeof(is_erased));
    uint32_t grp_loss[8];
    std::memset(grp_loss, 0, sizeof(grp_loss));
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || is_erased[nd]) {
            return LYNX_INVALID_ARGUMENT;
        }
        is_erased[nd] = true;
        const uint32_t g = node_group_of(plan, nd);
        if (g < h) {
            ++grp_loss[g];
        }
    }

    uint32_t tg = 0u, sa = 0u, sb = 0u;
    const uint32_t mode = classify_transpose_repair(plan, erased_nodes, erased_count, &tg, &sa, &sb);
    if (mode == 0u) {
        return LYNX_UNCORRECTABLE;
    }

    std::memset(out_rp, 0, sizeof(*out_rp));
    out_rp->erased_count = erased_count;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        out_rp->erased_nodes[i] = erased_nodes[i];
    }

    if (mode == 1u) {
        /* Either pure local XOR peeling OR single standalone global on D32/D64 */
        if (erased_count == 1u && node_group_of(plan, erased_nodes[0]) == h) {
            /* Standalone global P_j on D32/D64: read all K data shards */
            for (uint32_t d = 0u; d < plan->k; ++d) {
                for (uint32_t p = 0u; p < h; ++p) {
                    out_rp->helper_mask[d * h + p] = 1u;
                }
            }
            out_rp->is_fast_schedule = 0u;
        } else {
            /* Peeling singleton groups: for each group with 1 erasure, read all other n_g-1 nodes in that group */
            for (uint32_t i = 0u; i < erased_count; ++i) {
                const uint32_t g = node_group_of(plan, erased_nodes[i]);
                for (uint32_t s = 0u; s < n_g; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    if (!is_erased[ext_nd]) {
                        for (uint32_t p = 0u; p < h; ++p) {
                            out_rp->helper_mask[ext_nd * h + p] = 1u;
                        }
                    }
                }
            }
            out_rp->is_fast_schedule = 1u;
        }
    } else if (mode == 2u) {
        /* Exact 14.00S / 14.75S / 15.00S / 15.875S None-poisoned same-group pair repair! */
        for (uint32_t s = 0u; s < n_g; ++s) {
            if (s == sa || s == sb) {
                continue;
            }
            const uint32_t ext_nd = group_slot_to_ext(plan, tg, s);
            for (uint32_t p = 0u; p < h; ++p) {
                out_rp->helper_mask[ext_nd * h + p] = 1u;
            }
        }
        for (uint32_t og = 0u; og < h; ++og) {
            if (og == tg) {
                continue;
            }
            for (uint32_t s = 1u; s < n_g; ++s) {
                const uint32_t ext_nd = group_slot_to_ext(plan, og, s);
                out_rp->helper_mask[ext_nd * h + tg] = 1u;
            }
        }
        if (plan->is_all_symbol == 0u) {
            for (uint32_t j = 0u; j < h; ++j) {
                const uint32_t ext_g = plan->k + plan->l + j;
                out_rp->helper_mask[ext_g * h + tg] = 1u;
            }
        }
        out_rp->is_fast_schedule = 1u;
    } else {
        uint32_t l4_mg[8], l4_piv[8], l4_unk[8], l4_b = 0u;
        if (classify_l4_double_loss(plan, erased_nodes, erased_count, l4_mg, l4_piv, l4_unk, &l4_b)) {
            /* L4: Distributed double-loss schedule (24S D32 / 25S A32 / 28S D64 / 29.5S A64 at b=2):
             * Full surviving packets in the b affected groups; ONLY the b packet coords l4_mg[0..b-1] elsewhere! */
            bool in_mg[8] = {};
            for (uint32_t m = 0u; m < l4_b; ++m) {
                const uint32_t g = l4_mg[m];
                in_mg[g] = true;
                for (uint32_t s = 0u; s < n_g; ++s) {
                    if (s == l4_piv[m] || s == l4_unk[m]) {
                        continue;
                    }
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    for (uint32_t p = 0u; p < h; ++p) {
                        out_rp->helper_mask[ext_nd * h + p] = 1u;
                    }
                }
            }
            for (uint32_t og = 0u; og < h; ++og) {
                if (in_mg[og]) {
                    continue;
                }
                for (uint32_t s = 1u; s < n_g; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, og, s);
                    for (uint32_t m = 0u; m < l4_b; ++m) {
                        out_rp->helper_mask[ext_nd * h + l4_mg[m]] = 1u;
                    }
                }
            }
            if (plan->is_all_symbol == 0u) {
                for (uint32_t j = 0u; j < h; ++j) {
                    const uint32_t ext_g = plan->k + plan->l + j;
                    for (uint32_t m = 0u; m < l4_b; ++m) {
                        out_rp->helper_mask[ext_g * h + l4_mg[m]] = 1u;
                    }
                }
            }
            out_rp->is_fast_schedule = (l4_b < h) ? 1u : 0u;
        } else {
            /* General multi-loss: read surviving nodes (excluding unused intact-group local parities,
             * and BG-LX-08: excluding surviving standalone globals when u_data == 0, i.e. all groups have <= 1 loss). */
            bool max_one_per_grp = (plan->is_all_symbol == 0u);
            for (uint32_t g = 0u; g < h; ++g) {
                if (grp_loss[g] > 1u) {
                    max_one_per_grp = false;
                    break;
                }
            }
            for (uint32_t nd = 0u; nd < plan->n; ++nd) {
                if (is_erased[nd]) {
                    continue;
                }
                if (nd >= plan->k && nd < plan->k + plan->l && grp_loss[nd - plan->k] == 0u) {
                    continue;
                }
                if (max_one_per_grp && nd >= plan->k + plan->l) {
                    continue;
                }
                for (uint32_t p = 0u; p < h; ++p) {
                    out_rp->helper_mask[nd * h + p] = 1u;
                }
            }
            out_rp->is_fast_schedule = 0u;
        }
    }

    uint32_t first_pkts = 0u;
    bool eq_ok = true;
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        uint32_t np = 0u;
        for (uint32_t ps = 0u; ps < h; ++ps) {
            np += out_rp->helper_mask[nd * h + ps];
        }
        if (np > 0u) {
            ++out_rp->helper_nodes;
            out_rp->packets_read += np;
            if (first_pkts == 0u) {
                first_pkts = np;
            } else if (first_pkts != np) {
                eq_ok = false;
            }
            const uint32_t runs = count_phys_runs(plan, &out_rp->helper_mask[nd * h]);
            out_rp->total_extents += runs;
            if (runs > out_rp->max_helper_extents) {
                out_rp->max_helper_extents = runs;
            }
            const uint32_t g = node_group_of(plan, nd);
            if (g >= h || grp_loss[g] == 0u) {
                out_rp->remote_packets_read += np;
            }
        }
    }
    out_rp->equal_packed_feasible = eq_ok ? 1u : 0u;
    return LYNX_SUCCESS;
}

/* Invert square m x m matrix over GF(2^64) (m <= 16) */
bool mat_inv_gf64(Gf64Elem* mat, Gf64Elem* inv_out, uint32_t m) noexcept {
    for (uint32_t i = 0u; i < m * m; ++i) {
        inv_out[i] = gf64_zero();
    }
    for (uint32_t i = 0u; i < m; ++i) {
        inv_out[i * m + i] = gf64_one();
    }
    for (uint32_t col = 0u; col < m; ++col) {
        uint32_t piv = col;
        while (piv < m && gf64_is_zero(mat[piv * m + col])) {
            ++piv;
        }
        if (piv == m) {
            return false;
        }
        if (piv != col) {
            for (uint32_t j = 0u; j < m; ++j) {
                const Gf64Elem t0 = mat[col * m + j];
                mat[col * m + j]  = mat[piv * m + j];
                mat[piv * m + j]  = t0;
                const Gf64Elem t1 = inv_out[col * m + j];
                inv_out[col * m + j] = inv_out[piv * m + j];
                inv_out[piv * m + j] = t1;
            }
        }
        const Gf64Elem iv = gf64_inv(mat[col * m + col]);
        for (uint32_t j = 0u; j < m; ++j) {
            mat[col * m + j]     = gf64_mul(mat[col * m + j], iv);
            inv_out[col * m + j] = gf64_mul(inv_out[col * m + j], iv);
        }
        for (uint32_t r = 0u; r < m; ++r) {
            if (r == col || gf64_is_zero(mat[r * m + col])) {
                continue;
            }
            const Gf64Elem f = mat[r * m + col];
            for (uint32_t j = 0u; j < m; ++j) {
                mat[r * m + j]     = gf64_add(mat[r * m + j], gf64_mul(f, mat[col * m + j]));
                inv_out[r * m + j] = gf64_add(inv_out[r * m + j], gf64_mul(f, inv_out[col * m + j]));
            }
        }
    }
    return true;
}

/* Invert square m x m matrix over GF(2^256) (m <= 64, caller-supplied scratch arrays) */
bool mat_inv_gf256(Gf256Elem* mat, Gf256Elem* inv_out, uint32_t m) noexcept {
    for (uint32_t i = 0u; i < m * m; ++i) {
        inv_out[i] = gf256_zero();
    }
    for (uint32_t i = 0u; i < m; ++i) {
        inv_out[i * m + i] = gf256_one();
    }
    for (uint32_t col = 0u; col < m; ++col) {
        uint32_t piv = col;
        while (piv < m && gf256_is_zero(mat[piv * m + col])) {
            ++piv;
        }
        if (piv == m) {
            return false;
        }
        if (piv != col) {
            for (uint32_t j = 0u; j < m; ++j) {
                const Gf256Elem t0 = mat[col * m + j];
                mat[col * m + j]   = mat[piv * m + j];
                mat[piv * m + j]   = t0;
                const Gf256Elem t1 = inv_out[col * m + j];
                inv_out[col * m + j] = inv_out[piv * m + j];
                inv_out[piv * m + j] = t1;
            }
        }
        const Gf256Elem iv = gf256_inv(mat[col * m + col]);
        for (uint32_t j = 0u; j < m; ++j) {
            if (!gf256_is_zero(mat[col * m + j])) {
                mat[col * m + j] = gf256_mul(mat[col * m + j], iv);
            }
            if (!gf256_is_zero(inv_out[col * m + j])) {
                inv_out[col * m + j] = gf256_mul(inv_out[col * m + j], iv);
            }
        }
        for (uint32_t r = 0u; r < m; ++r) {
            if (r == col || gf256_is_zero(mat[r * m + col])) {
                continue;
            }
            const Gf256Elem f = mat[r * m + col];
            for (uint32_t j = 0u; j < m; ++j) {
                if (!gf256_is_zero(mat[col * m + j])) {
                    mat[r * m + j] = gf256_add(mat[r * m + j], gf256_mul(f, mat[col * m + j]));
                }
                if (!gf256_is_zero(inv_out[col * m + j])) {
                    inv_out[r * m + j] = gf256_add(inv_out[r * m + j], gf256_mul(f, inv_out[col * m + j]));
                }
            }
        }
    }
    return true;
}

struct TrUnkNode {
    bool     is_global;
    uint32_t g;
    uint32_t slot;
    uint32_t piv_slot;
    uint32_t ext_nd;
};

LYNX_NOINLINE bool build_and_inv_schur_64(
    const uint32_t k_schur[4][4],
    uint32_t       mg_cnt,
    Gf64Elem       sinv64[16 * 16]) noexcept {
    const uint32_t sdim = mg_cnt * mg_cnt;
    Gf64Elem smat64[16 * 16];
    for (uint32_t i = 0u; i < sdim * sdim; ++i) {
        smat64[i] = gf64_zero();
    }
    for (uint32_t r = 0u; r < mg_cnt; ++r) {
        for (uint32_t c = 0u; c < mg_cnt; ++c) {
            const uint32_t eq = r * mg_cnt + c;
            smat64[eq * sdim + eq] = gf64_one();
            for (uint32_t d = 0u; d < mg_cnt; ++d) {
                if (k_schur[r][d] != 0u) {
                    const uint32_t col = c * mg_cnt + d;
                    smat64[eq * sdim + col] = gf64_add(
                        smat64[eq * sdim + col],
                        gf64_scale_b(static_cast<uint16_t>(k_schur[r][d]), gf64_z()));
                }
            }
        }
    }
    return mat_inv_gf64(smat64, sinv64, sdim);
}

LYNX_NOINLINE bool build_and_inv_schur_256(
    const uint32_t k_schur[4][4],
    uint32_t       mg_cnt,
    Gf256Elem      sinv256[16 * 16]) noexcept {
    const uint32_t sdim = mg_cnt * mg_cnt;
    Gf256Elem smat256[16 * 16];
    for (uint32_t i = 0u; i < sdim * sdim; ++i) {
        smat256[i] = gf256_zero();
    }
    for (uint32_t r = 0u; r < mg_cnt; ++r) {
        for (uint32_t c = 0u; c < mg_cnt; ++c) {
            const uint32_t eq = r * mg_cnt + c;
            smat256[eq * sdim + eq] = gf256_one();
            for (uint32_t d = 0u; d < mg_cnt; ++d) {
                if (k_schur[r][d] != 0u) {
                    const uint32_t col = c * mg_cnt + d;
                    smat256[eq * sdim + col] = gf256_add(
                        smat256[eq * sdim + col],
                        gf256_scale_b(k_schur[r][d], gf256_z()));
                }
            }
        }
    }
    return mat_inv_gf256(smat256, sinv256, sdim);
}

LYNX_NOINLINE LynxResult repair_transpose_mode2(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           pkt_b,
    uint32_t              tg,
    uint32_t              sa,
    uint32_t              sb,
    uint8_t*              ws) noexcept {
    const uint32_t h       = plan->r;
    const uint32_t n_g     = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const bool is_all_sym  = (plan->is_all_symbol != 0u);

    uint32_t out_a_idx = 0u, out_b_idx = 1u;
    if (node_local_slot_of(plan, rp.erased_nodes[0]) != sa) {
        out_a_idx = 1u;
        out_b_idx = 0u;
    }
    const uint32_t da_tg = plan->tr_A_cols[tg][sa][tg] ^ plan->tr_A_cols[tg][sb][tg];
    const uint32_t db    = plan->tr_raw_b[tg][sa] ^ plan->tr_raw_b[tg][sb];
    if (db == 0u) {
        return LYNX_UNCORRECTABLE;
    }

    /* Hoist inv_denom & z_db_inv matrix expansions ONCE outside the strip loop! */
    uint16_t inv_denom_m16[16], z_db_inv_m16[16];
    uint32_t inv_denom_m32[64], z_db_inv_m32[64];
    if (plan->base_field_bits == 16u) {
        const Gf64Elem denom = gf64_add(
            gf64_scale_b(static_cast<uint16_t>(da_tg), gf64_one()),
            gf64_scale_b(static_cast<uint16_t>(db), gf64_z()));
        gf64_elem_to_mat16(gf64_inv(denom), inv_denom_m16);
        gf64_elem_to_mat16(gf64_inv(gf64_scale_b(static_cast<uint16_t>(db), gf64_z())), z_db_inv_m16);
    } else {
        const Gf256Elem denom = gf256_add(
            gf256_scale_b(da_tg, gf256_one()),
            gf256_scale_b(db, gf256_z()));
        gf256_elem_to_mat32(gf256_inv(denom), inv_denom_m32);
        gf256_elem_to_mat32(gf256_inv(gf256_scale_b(db, gf256_z())), z_db_inv_m32);
    }

    uint32_t home_ext[10];
    uint32_t home_cnt = 0u;
    uint16_t subz_c16[10];
    uint32_t subz_slots[10];
    uint32_t subz_cnt = 0u;
    for (uint32_t s = 0u; s < n_g; ++s) {
        if (s == sa || s == sb) {
            continue;
        }
        const uint32_t ext_nd = group_slot_to_ext(plan, tg, s);
        home_ext[home_cnt++] = ext_nd;
        if (s >= 1u && plan->tr_raw_b[tg][s] != 0u) {
            subz_slots[subz_cnt] = ext_nd;
            subz_c16[subz_cnt]   = static_cast<uint16_t>(plan->tr_raw_b[tg][s]);
            ++subz_cnt;
        }
    }
    const uint32_t b_sb = plan->tr_raw_b[tg][sb];
    if (b_sb != 0u) {
        subz_c16[subz_cnt] = static_cast<uint16_t>(b_sb);
    }
    const uint32_t tot_sz16 = subz_cnt + ((b_sb != 0u) ? 1u : 0u);
    uint8_t subz_m8[2 * 10];
    if (plan->base_field_bits == 16u && tot_sz16 > 0u) {
        for (uint32_t i = 0u; i < tot_sz16; ++i) {
            subz_m8[0u * tot_sz16 + i] = static_cast<uint8_t>(subz_c16[i] & 0xFFu);
            subz_m8[1u * tot_sz16 + i] = static_cast<uint8_t>(subz_c16[i] >> 8u);
        }
    }

    /*
     * Single-pass cold-DRAM Mode-2 Pair Repair (8 KiB L2-hot strips on D32/A32 & D64/A64):
     *   - Fuses loc_ab[j] + sub_z_all[j] (pure GF(2^8) 2xtot_sz matvec on D32/A32!) per packet j.
     *   - Evaluates r_vec[0..h-1] via Moore-Butterfly (moore32 eo16 / moore64) + fast_gf32_tr_rawb_strip!
     *   - Workspace: 32 * s_stride on D32/A32 <= 181; 36 * s_stride on D64/A64 <= 709.
     */
    const std::size_t strip_b  = 8192u;
    const std::size_t s_stride = round_up_64((pkt_b < strip_b) ? pkt_b : strip_b);
    uint8_t* loc_ab    = ws;
    uint8_t* sub_z_all = loc_ab + static_cast<std::size_t>(h) * s_stride;
    uint8_t* r_vec     = sub_z_all + static_cast<std::size_t>(h) * s_stride;
    uint8_t* q_tmp     = r_vec + static_cast<std::size_t>(h) * s_stride;
    uint8_t* tmp_a     = q_tmp + static_cast<std::size_t>(h) * s_stride;
    uint8_t* tmp_b     = tmp_a + s_stride;
    uint8_t* tmp_c     = tmp_b + s_stride;
    uint8_t* tmp_d     = tmp_c + s_stride;
    uint8_t* eo16[16] = {};
    if (plan->base_field_bits == 16u) {
        for (uint32_t i = 0u; i < 16u; ++i) {
            eo16[i] = tmp_a + static_cast<std::size_t>(i) * s_stride;
        }
    }

    for (std::size_t off = 0u; off < pkt_b; off += strip_b) {
        const std::size_t rem = pkt_b - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        /* 1. Fused home-group XOR + sub_z_all[j] (single read of home group per packet j!). */
        for (uint32_t j = 0u; j < h; ++j) {
            uint8_t* const lp = loc_ab + static_cast<std::size_t>(j) * s_stride;
            const uint8_t* lsrcs[9];
            for (uint32_t i = 0u; i < home_cnt; ++i) {
                lsrcs[i] = helper_packets[home_ext[i] * h + j] + off;
            }
            kt.xor_multi_region(lp, lsrcs, home_cnt, len, false);

            uint8_t* const sz_dst = sub_z_all + static_cast<std::size_t>(j) * s_stride;
            if (plan->base_field_bits == 16u) {
                if (j != tg) {
                    const uint8_t* sz_in[10];
                    for (uint32_t i = 0u; i < subz_cnt; ++i) {
                        sz_in[i] = helper_packets[subz_slots[i] * h + j] + off;
                    }
                    if (b_sb != 0u) {
                        sz_in[subz_cnt] = lp;
                    }
                    if (tot_sz16 == 0u) {
                        std::memset(sz_dst, 0, len);
                    } else {
                        uint8_t* sz_out2[2] = {sz_dst, tmp_a};
                        kt.gf8_matvec(subz_m8, 2u, tot_sz16, sz_in, sz_out2, len, false);
                        kt.gf16_muladd(sz_dst, tmp_a, 0x0100u, len);
                    }
                }
            } else {
                const uint8_t* slot_ptrs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
                for (uint32_t s = 1u; s < n_g; ++s) {
                    if (s == sa) {
                        continue;
                    }
                    if (s == sb) {
                        slot_ptrs[s - 1u] = lp;
                    } else {
                        const uint32_t ext_nd = group_slot_to_ext(plan, tg, s);
                        slot_ptrs[s - 1u] = helper_packets[ext_nd * h + j] + off;
                    }
                }
                uint8_t* tmp3[3] = {tmp_a, tmp_b, tmp_c};
                fast_gf32_tr_rawb_strip(kt, is_all_sym, true, slot_ptrs, sz_dst, tmp3, len);
            }
        }

        /* 2. Moore-Butterfly evaluation of r_vec[0..h-1] at packet tg + tr_d_row scaling! */
        uint8_t* rv_out[8];
        uint8_t* q_ptrs[8];
        for (uint32_t j = 0u; j < h; ++j) {
            rv_out[j] = r_vec + static_cast<std::size_t>(j) * s_stride;
            q_ptrs[j] = q_tmp + static_cast<std::size_t>(j) * s_stride;
        }
        if (plan->base_field_bits == 16u) {
            const uint8_t* grp_ptrs[4][9] = {};
            for (uint32_t og = 0u; og < 4u; ++og) {
                for (uint32_t s = 1u; s < n_g; ++s) {
                    if (og == tg && s == sa) {
                        continue;
                    }
                    if (og == tg && s == sb) {
                        grp_ptrs[og][s - 1u] = loc_ab + static_cast<std::size_t>(tg) * s_stride;
                    } else {
                        const uint32_t ext_nd = group_slot_to_ext(plan, og, s);
                        grp_ptrs[og][s - 1u] = helper_packets[ext_nd * 4u + tg] + off;
                    }
                }
            }
            uint8_t* out_l4[4] = {nullptr, nullptr, nullptr, nullptr};
            out_l4[tg] = sub_z_all + static_cast<std::size_t>(tg) * s_stride;
            uint8_t* eo4[4] = {tmp_a, tmp_b, tmp_c, tmp_d};
            moore32_group_eval_strip(kt, is_all_sym, grp_ptrs, rv_out, out_l4, q_ptrs, eo4, eo16, len);
            if (!is_all_sym) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t ext_g = plan->k + plan->l + j;
                    kt.xor_acc(rv_out[j], helper_packets[ext_g * 4u + tg] + off, len);
                }
            }
            /* Scale rv_out[j] by tr_d_row[j] = {1, 0x12, 0x0100, 0x1200} without copies! */
            kt.gf8_mul(q_ptrs[1], rv_out[1], 0x12u, len);
            rv_out[1] = q_ptrs[1];
            kt.gf16_mul(rv_out[2], rv_out[2], 0x0100u, len);
            kt.gf16_mul(rv_out[3], rv_out[3], 0x1200u, len);
        } else {
            Moore64Term terms[72];
            std::size_t n_terms = 0u;
            for (uint32_t og = 0u; og < 8u; ++og) {
                for (uint32_t s = 1u; s < n_g; ++s) {
                    if (og == tg && s == sa) {
                        continue;
                    }
                    const uint8_t* ptr = nullptr;
                    if (og == tg && s == sb) {
                        ptr = loc_ab + static_cast<std::size_t>(tg) * s_stride;
                    } else {
                        const uint32_t ext_nd = group_slot_to_ext(plan, og, s);
                        ptr = helper_packets[ext_nd * 8u + tg] + off;
                    }
                    terms[n_terms++] = {ptr, static_cast<uint8_t>(og), static_cast<uint8_t>(s - 1u)};
                }
            }
            uint8_t* tmp2[2] = {tmp_a, tmp_b};
            moore64_eval_all8_strip(kt, is_all_sym, true, terms, n_terms, rv_out, q_ptrs, tmp2, len);
            if (!is_all_sym) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t ext_g = plan->k + plan->l + j;
                    kt.xor_acc(rv_out[j], helper_packets[ext_g * 8u + tg] + off, len);
                }
            }
            /* Scale rv_out[j] by tr_d_row[j] = kB8[j] into q_ptrs[j] (100% disjoint, 0 gf32_split_matvec!). */
            for (uint32_t j = 1u; j < 8u; ++j) {
                moore_scale_kb8_split(kt, q_ptrs[j], rv_out[j], j, len, true, false, tmp_a);
                rv_out[j] = q_ptrs[j];
            }
        }

        /* 3. Fold z * sub_z_all[j] into rv_out[j]! */
        for (uint32_t j = 0u; j < h; ++j) {
            bulk_tr_mul_z_add(plan, kt, rv_out[j], sub_z_all + static_cast<std::size_t>(j) * s_stride,
                              1u, len, tmp_a, tmp_b, tmp_c);
        }

        uint8_t* u_tg_dst = out_recovered[out_a_idx] + static_cast<std::size_t>(tg) * pkt_b + off;
        uint8_t* b_tg_dst = out_recovered[out_b_idx] + static_cast<std::size_t>(tg) * pkt_b + off;
        if (plan->base_field_bits == 16u) {
            bulk_gf64_mul_mat16(kt, u_tg_dst, rv_out[tg], inv_denom_m16, len, false);
            kt.xor_diff(loc_ab + static_cast<std::size_t>(tg) * s_stride, u_tg_dst, b_tg_dst, len);
            for (uint32_t j = 0u; j < h; ++j) {
                if (j == tg) {
                    continue;
                }
                const uint32_t da_j = plan->tr_A_cols[tg][sa][j] ^ plan->tr_A_cols[tg][sb][j];
                if (da_j != 0u) {
                    bulk_gf64_scale_b_add(kt, rv_out[j], u_tg_dst, static_cast<uint16_t>(da_j), len);
                }
                uint8_t* u_j_dst = out_recovered[out_a_idx] + static_cast<std::size_t>(j) * pkt_b + off;
                uint8_t* b_j_dst = out_recovered[out_b_idx] + static_cast<std::size_t>(j) * pkt_b + off;
                bulk_gf64_mul_mat16(kt, u_j_dst, rv_out[j], z_db_inv_m16, len, false);
                kt.xor_diff(loc_ab + static_cast<std::size_t>(j) * s_stride, u_j_dst, b_j_dst, len);
            }
        } else {
            bulk_gf256_mul_mat32(kt, u_tg_dst, rv_out[tg], inv_denom_m32, len, false);
            kt.xor_diff(loc_ab + static_cast<std::size_t>(tg) * s_stride, u_tg_dst, b_tg_dst, len);
            for (uint32_t j = 0u; j < h; ++j) {
                if (j == tg) {
                    continue;
                }
                const uint32_t da_j = plan->tr_A_cols[tg][sa][j] ^ plan->tr_A_cols[tg][sb][j];
                if (da_j != 0u) {
                    bulk_gf256_scale_b_add(kt, rv_out[j], u_tg_dst, da_j, len, tmp_a, tmp_b);
                }
                uint8_t* u_j_dst = out_recovered[out_a_idx] + static_cast<std::size_t>(j) * pkt_b + off;
                uint8_t* b_j_dst = out_recovered[out_b_idx] + static_cast<std::size_t>(j) * pkt_b + off;
                bulk_gf256_mul_mat32(kt, u_j_dst, rv_out[j], z_db_inv_m32, len, false);
                kt.xor_diff(loc_ab + static_cast<std::size_t>(j) * s_stride, u_j_dst, b_j_dst, len);
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE bool repair_transpose_mode3_schur(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const bool            is_erased[80],
    const uint32_t        out_idx_of[80],
    const uint8_t*        avail_pkt[80][8],
    const uint32_t        grp_piv_slot[8],
    const uint32_t        multi_grps[8],
    const uint8_t         grp_to_mg[8],
    uint32_t              mg_cnt,
    const TrUnkNode       unk_nodes[8],
    uint32_t              U,
    uint8_t* const*       out_recovered,
    std::size_t           pkt_b,
    std::size_t           stride,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    (void)stride;
    const uint32_t h      = plan->r;
    const uint32_t n_g    = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const bool is_all_sym = (plan->is_all_symbol != 0u);
    if (mg_cnt == 0u || mg_cnt > 4u || U == 0u || U > h) {
        return false;
    }

    uint32_t m_a[8][8];
    uint32_t db_u[8];
    for (uint32_t ui = 0u; ui < U; ++ui) {
        const TrUnkNode& un = unk_nodes[ui];
        db_u[ui] = plan->tr_raw_b[un.g][un.slot] ^ plan->tr_raw_b[un.g][un.piv_slot];
        for (uint32_t j = 0u; j < h; ++j) {
            m_a[j][ui] = plan->tr_A_cols[un.g][un.slot][j] ^ plan->tr_A_cols[un.g][un.piv_slot][j];
        }
    }

    /*
     * Row priority for sel_j[0..U-1]:
     *   - D64/A64 (h==8): prefer {7..4} non-multi-group first (BOTH half-cost hi4 AND decoupled Schur!),
     *     then {7..4} multi-group (preserves hi4!), then {3..0} non-multi-group, then {3..0} multi-group.
     *   - D32/A32 (h==4): prefer non-multi-group rows first (decouples Schur whenever U <= h - mg_cnt!).
     */
    uint32_t a_w[8][8];
    uint32_t rids[8];
    uint32_t r_cnt = 0u;
    if (plan->base_field_bits == 32u) {
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t hi_lo = (pass < 2u) ? 4u : 0u;
            const bool want_non_mg = ((pass & 1u) == 0u);
            for (uint32_t k = 4u; k > 0u; --k) {
                const uint32_t row = hi_lo + (k - 1u);
                if (!is_all_sym && is_erased[plan->k + plan->l + row]) {
                    continue;
                }
                const bool is_non_mg = (grp_to_mg[row] == 255u);
                if (is_non_mg == want_non_mg) {
                    rids[r_cnt++] = row;
                }
            }
        }
    } else {
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const bool want_non_mg = (pass == 0u);
            for (uint32_t row = 0u; row < h; ++row) {
                if (!is_all_sym && is_erased[plan->k + plan->l + row]) {
                    continue;
                }
                const bool is_non_mg = (grp_to_mg[row] == 255u);
                if (is_non_mg == want_non_mg) {
                    rids[r_cnt++] = row;
                }
            }
        }
    }
    if (U > r_cnt) {
        return false;
    }
    for (uint32_t j = 0u; j < r_cnt; ++j) {
        const uint32_t row = rids[j];
        for (uint32_t ui = 0u; ui < U; ++ui) {
            a_w[j][ui] = m_a[row][ui];
        }
    }
    uint32_t sel_j[8];
    for (uint32_t col = 0u; col < U; ++col) {
        uint32_t piv = col;
        while (piv < r_cnt && a_w[piv][col] == 0u) {
            ++piv;
        }
        if (piv == r_cnt) {
            return false;
        }
        if (piv != col) {
            const uint32_t tr = rids[col]; rids[col] = rids[piv]; rids[piv] = tr;
            for (uint32_t c = col; c < U; ++c) {
                const uint32_t tv = a_w[col][c]; a_w[col][c] = a_w[piv][c]; a_w[piv][c] = tv;
            }
        }
        const uint32_t iv = base_inv_u32(plan->base_field_bits, a_w[col][col]);
        for (uint32_t r = col + 1u; r < r_cnt; ++r) {
            if (a_w[r][col] == 0u) {
                continue;
            }
            const uint32_t f = base_mul_u32(plan->base_field_bits, a_w[r][col], iv);
            for (uint32_t c = col; c < U; ++c) {
                a_w[r][c] ^= base_mul_u32(plan->base_field_bits, f, a_w[col][c]);
            }
        }
        sel_j[col] = rids[col];
    }

    uint32_t minv_b[64];
    uint16_t minv16[64];
    uint32_t minv_a32[64];
    uint16_t minv_a16[64];
    if (plan->base_field_bits == 16u) {
        uint16_t sq16[64];
        for (uint32_t r = 0u; r < U; ++r) {
            for (uint32_t c = 0u; c < U; ++c) {
                sq16[r * U + c] = static_cast<uint16_t>(m_a[sel_j[r]][c]);
            }
        }
        if (!mat_inv_gf16(sq16, minv16, U)) {
            return false;
        }
        for (uint32_t r = 0u; r < U; ++r) {
            for (uint32_t c = 0u; c < U; ++c) {
                minv_b[r * U + c]   = minv16[r * U + c];
                minv_a16[r * U + c] = gf16_mul_s(minv16[r * U + c], static_cast<uint16_t>(plan->tr_d_row[sel_j[c]]));
                minv_a32[r * U + c] = minv_a16[r * U + c];
            }
        }
    } else {
        uint32_t sq32[64];
        for (uint32_t r = 0u; r < U; ++r) {
            for (uint32_t c = 0u; c < U; ++c) {
                sq32[r * U + c] = m_a[sel_j[r]][c];
            }
        }
        if (!mat_inv_gf32(sq32, minv_b, U)) {
            return false;
        }
        for (uint32_t r = 0u; r < U; ++r) {
            for (uint32_t c = 0u; c < U; ++c) {
                minv_a32[r * U + c] = gf32_mul_s(minv_b[r * U + c], plan->tr_d_row[sel_j[c]]);
                minv_a16[r * U + c] = 0u;
            }
        }
    }

    bool all_hi4 = (plan->base_field_bits == 32u && U <= 4u);
    if (all_hi4) {
        for (uint32_t k = 0u; k < U; ++k) {
            if (sel_j[k] < 4u) {
                all_hi4 = false;
                break;
            }
        }
    }

    /* Map packet p -> sel_k (0..U-1) and non-multi-group sel_j packets -> compact yk_slot. */
    uint8_t sel_k_of_p[8];
    uint8_t yk_slot_of_t[8];
    for (uint32_t p = 0u; p < 8u; ++p) {
        sel_k_of_p[p]   = 255u;
        yk_slot_of_t[p] = 255u;
    }
    uint32_t yk_t_cnt = 0u;
    for (uint32_t k = 0u; k < U; ++k) {
        const uint32_t j = sel_j[k];
        sel_k_of_p[j] = static_cast<uint8_t>(k);
        if (grp_to_mg[j] == 255u) {
            yk_slot_of_t[j] = static_cast<uint8_t>(yk_t_cnt++);
        }
    }

    uint32_t p_top[8][8];
    std::memset(p_top, 0, sizeof(p_top));
    for (uint32_t ui = 0u; ui < U; ++ui) {
        for (uint32_t k = 0u; k < U; ++k) {
            p_top[ui][sel_j[k]] = minv_b[ui * U + k];
        }
    }
    /* L5: Generalized Reduced Schur (b^2 -> f^2 where f = |G_E \cap sel_j|)! */
    uint8_t f_idx[4] = {};
    uint8_t f_of_mg[4] = {255u, 255u, 255u, 255u};
    uint32_t f_cnt = 0u;
    for (uint32_t d = 0u; d < mg_cnt; ++d) {
        if (sel_k_of_p[multi_grps[d]] != 255u) {
            f_of_mg[d] = static_cast<uint8_t>(f_cnt);
            f_idx[f_cnt++] = static_cast<uint8_t>(d);
        }
    }

    uint16_t pmg16[8 * 4];
    uint32_t pmg32[8 * 4];
    bool schur_decoupled = (f_cnt == 0u);
    if (!schur_decoupled) {
        bool any_nz = false;
        for (uint32_t ui = 0u; ui < U; ++ui) {
            for (uint32_t df = 0u; df < f_cnt; ++df) {
                const uint32_t v = p_top[ui][multi_grps[f_idx[df]]];
                pmg16[ui * f_cnt + df] = static_cast<uint16_t>(v);
                pmg32[ui * f_cnt + df] = v;
                if (v != 0u) {
                    any_nz = true;
                }
            }
        }
        if (!any_nz) {
            schur_decoupled = true;
        }
    }

    /* Precompute U <= 2 normalized row coefficients on D64/A64 for direct 1xN / 2xN row-matvec pruning! */
    const bool use_direct_u2_32 = (plan->base_field_bits == 32u && U <= 2u);
    uint32_t u2_dj_inv[2] = {0u, 0u};
    if (use_direct_u2_32) {
        for (uint32_t k = 0u; k < U; ++k) {
            u2_dj_inv[k] = gf32_inv_s(plan->tr_d_row[sel_j[k]]);
        }
    }

    /* Compute exact single-pass strip_b fitting all L2-hot buffers cleanly in caller ws! */
    const uint32_t sdim = schur_decoupled ? 0u : (f_cnt * f_cnt);
    const std::size_t c_slots = schur_decoupled ? 0u : static_cast<std::size_t>(mg_cnt * f_cnt);
    const std::size_t y_slots = schur_decoupled ? 0u : static_cast<std::size_t>(sdim + ((f_cnt < mg_cnt) ? f_cnt : 0u));
    const std::size_t p1_slots = (plan->base_field_bits == 16u)
                                     ? 24u
                                     : (use_direct_u2_32 ? 4u : (all_hi4 ? 16u : 19u));
    const std::size_t p2_slots = static_cast<std::size_t>(mg_cnt * yk_t_cnt) + c_slots + y_slots +
                                 static_cast<std::size_t>(U + 3u);
    const std::size_t sc_slots = (p1_slots > p2_slots) ? p1_slots : p2_slots;
    const std::size_t tot_slots = static_cast<std::size_t>(mg_cnt * h + 2u * h * U) + sc_slots;
    const std::size_t mat_need  = (!schur_decoupled && plan->base_field_bits == 32u) ? 16384u : 0u;

    std::size_t strip_b = 0u;
    const std::size_t pref_max = (plan->base_field_bits == 16u) ? 8192u : 4096u;
    static const std::size_t kCands[3] = {16384u, 8192u, 4096u};
    for (std::size_t ci = 0u; ci < 3u; ++ci) {
        const std::size_t cb = kCands[ci];
        if (cb > pref_max || cb > pkt_b) {
            continue;
        }
        if (tot_slots * round_up_64(cb) + mat_need <= ws_bytes) {
            strip_b = cb;
            break;
        }
    }
    if (strip_b == 0u) {
        const std::size_t cb = (pkt_b < 4096u) ? pkt_b : 4096u;
        if (tot_slots * round_up_64(cb) + mat_need > ws_bytes) {
            return false;
        }
        strip_b = cb;
    }
    const std::size_t s_str = round_up_64((pkt_b < strip_b) ? pkt_b : strip_b);

    /* Invert reduced f^2 x f^2 Schur matrix ONLY when G_E \cap sel_j != empty! */
    uint32_t  k_schur[4][4];
    std::memset(k_schur, 0, sizeof(k_schur));
    Gf64Elem  sinv64[16 * 16];
    Gf256Elem sinv256[16 * 16];
    uint16_t  sinv_m16[16 * 16];
    uint32_t* mat32_sc = (!schur_decoupled && plan->base_field_bits == 32u)
        ? start_u32_array(ws + tot_slots * s_str, 4096u)
        : nullptr;
    if (!schur_decoupled) {
        for (uint32_t r = 0u; r < mg_cnt; ++r) {
            const uint32_t gr = multi_grps[r];
            for (uint32_t d = 0u; d < mg_cnt; ++d) {
                const uint32_t gd = multi_grps[d];
                uint32_t acc = 0u;
                for (uint32_t ui = 0u; ui < U; ++ui) {
                    if (unk_nodes[ui].g == gr) {
                        acc ^= base_mul_u32(plan->base_field_bits, db_u[ui], p_top[ui][gd]);
                    }
                }
                k_schur[r][d] = acc;
            }
        }
        uint32_t k_red[4][4];
        std::memset(k_red, 0, sizeof(k_red));
        for (uint32_t rf = 0u; rf < f_cnt; ++rf) {
            for (uint32_t df = 0u; df < f_cnt; ++df) {
                k_red[rf][df] = k_schur[f_idx[rf]][f_idx[df]];
            }
        }
        if (plan->base_field_bits == 16u) {
            if (!build_and_inv_schur_64(k_red, f_cnt, sinv64)) {
                return false;
            }
            if (sdim <= 4u) {
                const std::size_t md = 4u * sdim;
                for (uint32_t r = 0u; r < sdim; ++r) {
                    for (uint32_t c = 0u; c < sdim; ++c) {
                        uint16_t m16[16];
                        if (gf64_is_zero(sinv64[r * sdim + c])) {
                            std::memset(m16, 0, sizeof(m16));
                        } else {
                            gf64_elem_to_mat16(sinv64[r * sdim + c], m16);
                        }
                        for (uint32_t lr = 0u; lr < 4u; ++lr) {
                            for (uint32_t lc = 0u; lc < 4u; ++lc) {
                                sinv_m16[(4u * r + lr) * md + (4u * c + lc)] = m16[lr * 4u + lc];
                            }
                        }
                    }
                }
            }
        } else {
            if (!build_and_inv_schur_256(k_red, f_cnt, sinv256)) {
                return false;
            }
            if (sdim <= 4u) {
                const std::size_t md = 8u * sdim;
                for (uint32_t r = 0u; r < sdim; ++r) {
                    for (uint32_t c = 0u; c < sdim; ++c) {
                        uint32_t m32[64];
                        if (gf256_is_zero(sinv256[r * sdim + c])) {
                            std::memset(m32, 0, sizeof(m32));
                        } else {
                            gf256_elem_to_mat32(sinv256[r * sdim + c], m32);
                        }
                        for (uint32_t lr = 0u; lr < 8u; ++lr) {
                            for (uint32_t lc = 0u; lc < 8u; ++lc) {
                                mat32_sc[(8u * r + lr) * md + (8u * c + lc)] = m32[lr * 8u + lc];
                            }
                        }
                    }
                }
            }
        }
    }

    uint8_t* const loc_all = ws;
    uint8_t* const a_rhs   = loc_all + static_cast<std::size_t>(mg_cnt * h) * s_str;
    uint8_t* const b_rhs   = a_rhs + static_cast<std::size_t>(h * U) * s_str;
    uint8_t* const sc_base = b_rhs + static_cast<std::size_t>(h * U) * s_str;

    /* Pass-2/3 scratch aliases inside sc_base */
    uint8_t* const yk_base = sc_base;
    uint8_t* const c_buf   = yk_base + static_cast<std::size_t>(mg_cnt * yk_t_cnt) * s_str;
    uint8_t* const y_unk   = c_buf + c_slots * s_str;
    uint8_t* const z_acc   = y_unk + y_slots * s_str;
    uint8_t* const tmp_a   = z_acc + static_cast<std::size_t>(U) * s_str;
    uint8_t* const tmp_b   = tmp_a + s_str;
    uint8_t* const tmp_c   = tmp_b + s_str;

    uint8_t* za_ptrs[8];
    for (uint32_t k = 0u; k < U; ++k) {
        za_ptrs[k] = z_acc + static_cast<std::size_t>(k) * s_str;
    }
    const uint8_t* c_ptrs[16] = {};
    uint8_t* y_ptrs[16] = {};
    if (!schur_decoupled) {
        for (uint32_t rf = 0u; rf < f_cnt; ++rf) {
            for (uint32_t cf = 0u; cf < f_cnt; ++cf) {
                c_ptrs[rf * f_cnt + cf] = c_buf + static_cast<std::size_t>(f_idx[rf] * f_cnt + cf) * s_str;
                y_ptrs[rf * f_cnt + cf] = y_unk + static_cast<std::size_t>(rf * f_cnt + cf) * s_str;
            }
        }
    }

    /*
     * SINGLE-PASS MOORE-BUTTERFLY TRANSPOSE SCHUR ENGINE:
     * Reads every surviving cold shard packet p = 0..h-1 EXACTLY ONCE per strip (16 KiB on D32/A32,
     * 8 KiB on D64/A64), simultaneously producing A_rhs[p][0..U-1] and B_rhs[0..h-1][sel_k(p)]!
     * Then solves all non-multi packets, coupled multi-group Schur system, and pivots 100% L2-hot!
     */
    for (std::size_t off = 0u; off < pkt_b; off += strip_b) {
        const std::size_t rem = pkt_b - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        /* SUB-PASS 1: Single cold-DRAM scan over packet p = 0..h-1! */
        for (uint32_t p = 0u; p < h; ++p) {
            for (uint32_t m = 0u; m < mg_cnt; ++m) {
                const uint32_t g = multi_grps[m];
                const uint8_t* lsrcs[9];
                std::size_t lcnt = 0u;
                for (uint32_t s = 0u; s < n_g; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    if (!is_erased[ext_nd]) {
                        lsrcs[lcnt++] = avail_pkt[ext_nd][p] + off;
                    }
                }
                kt.xor_multi_region(loc_all + static_cast<std::size_t>(m * h + p) * s_str,
                                    lsrcs, lcnt, len, false);
            }

            const uint8_t kp = sel_k_of_p[p];
            if (plan->base_field_bits == 16u) {
                const uint8_t* grp_ptrs[4][9] = {};
                for (uint32_t g = 0u; g < 4u; ++g) {
                    for (uint32_t s = 1u; s < n_g; ++s) {
                        const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                        if (!is_erased[ext_nd]) {
                            grp_ptrs[g][s - 1u] = avail_pkt[ext_nd][p] + off;
                        } else if (grp_piv_slot[g] == s) {
                            grp_ptrs[g][s - 1u] = loc_all + static_cast<std::size_t>(grp_to_mg[g] * 4u + p) * s_str;
                        }
                    }
                }
                /* Direct write into a_rhs[p][k] (tr_d_row absorbed into minv_a16 -> 0 copies/muls!) */
                uint8_t* p_out4[4];
                uint32_t un_idx = 0u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8_t kj = sel_k_of_p[j];
                    if (kj != 255u) {
                        p_out4[j] = a_rhs + static_cast<std::size_t>(p * U + kj) * s_str;
                    } else {
                        p_out4[j] = sc_base + static_cast<std::size_t>(un_idx++) * s_str;
                    }
                }
                uint8_t* q_hi4[4] = {sc_base + 4u * s_str, sc_base + 5u * s_str, sc_base + 6u * s_str, sc_base + 7u * s_str};
                uint8_t* eo16[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    eo16[i] = sc_base + static_cast<std::size_t>(8u + i) * s_str;
                }
                uint8_t* eo4[4] = {eo16[0], eo16[1], eo16[2], eo16[3]};
                uint8_t* out_l4[4] = {nullptr, nullptr, nullptr, nullptr};
                if (kp != 255u) {
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        out_l4[g] = b_rhs + static_cast<std::size_t>(g * U + kp) * s_str;
                    }
                }
                moore32_group_eval_strip(kt, is_all_sym, grp_ptrs, p_out4, out_l4, q_hi4, eo4, eo16, len);
                if (!is_all_sym) {
                    for (uint32_t k = 0u; k < U; ++k) {
                        const uint32_t j = sel_j[k];
                        const uint32_t ext_g = plan->k + plan->l + j;
                        kt.xor_acc(a_rhs + static_cast<std::size_t>(p * U + k) * s_str, avail_pkt[ext_g][p] + off, len);
                    }
                }
            } else {
                Moore64Term terms[72];
                std::size_t n_terms = 0u;
                for (uint32_t g = 0u; g < 8u; ++g) {
                    for (uint32_t s = 1u; s < n_g; ++s) {
                        const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                        const uint8_t* ptr = nullptr;
                        if (!is_erased[ext_nd]) {
                            ptr = avail_pkt[ext_nd][p] + off;
                        } else if (grp_piv_slot[g] == s) {
                            ptr = loc_all + static_cast<std::size_t>(grp_to_mg[g] * 8u + p) * s_str;
                        }
                        if (ptr != nullptr) {
                            terms[n_terms++] = {ptr, static_cast<uint8_t>(g), static_cast<uint8_t>(s - 1u)};
                        }
                    }
                }
                if (use_direct_u2_32) {
                    const uint8_t* u_in[74];
                    uint32_t u_mat[2 * 74];
                    std::size_t u_cols = 0u;
                    for (std::size_t ti = 0u; ti < n_terms; ++ti) {
                        const uint32_t tg = terms[ti].g;
                        const uint32_t ts = static_cast<uint32_t>(terms[ti].s) + 1u;
                        uint32_t c0 = gf32_mul_s(plan->tr_A_cols[tg][ts][sel_j[0]], u2_dj_inv[0]);
                        uint32_t c1 = (U == 2u) ? gf32_mul_s(plan->tr_A_cols[tg][ts][sel_j[1]], u2_dj_inv[1]) : 0u;
                        if ((c0 | c1) != 0u) {
                            u_in[u_cols] = terms[ti].ptr;
                            u_mat[0u * 74u + u_cols] = c0;
                            if (U == 2u) {
                                u_mat[1u * 74u + u_cols] = c1;
                            }
                            ++u_cols;
                        }
                    }
                    if (!is_all_sym) {
                        for (uint32_t k = 0u; k < U; ++k) {
                            const uint32_t ext_g = plan->k + plan->l + sel_j[k];
                            u_in[u_cols] = avail_pkt[ext_g][p] + off;
                            u_mat[0u * 74u + u_cols] = (k == 0u) ? 1u : 0u;
                            if (U == 2u) {
                                u_mat[1u * 74u + u_cols] = (k == 1u) ? 1u : 0u;
                            }
                            ++u_cols;
                        }
                    }
                    if (U == 2u && u_cols > 0u) {
                        std::memmove(&u_mat[u_cols], &u_mat[74u], u_cols * sizeof(uint32_t));
                    }
                    uint8_t* a_out_u[2] = {
                        a_rhs + static_cast<std::size_t>(p * U + 0u) * s_str,
                        (U == 2u) ? (a_rhs + static_cast<std::size_t>(p * U + 1u) * s_str) : nullptr
                    };
                    if (u_cols == 0u) {
                        for (uint32_t k = 0u; k < U; ++k) {
                            std::memset(a_out_u[k], 0, len);
                        }
                    } else {
                        bulk_gf256_scale_matvec(kt, u_mat, U, u_cols, u_in, a_out_u, len, false);
                    }
                    if (kp != 255u) {
                        uint8_t* tmp3[3] = {sc_base + 0u * s_str, sc_base + 1u * s_str, sc_base + 2u * s_str};
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            const uint8_t* slot_ptrs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
                            for (uint32_t s = 1u; s < n_g; ++s) {
                                const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                                if (!is_erased[ext_nd]) {
                                    slot_ptrs[s - 1u] = avail_pkt[ext_nd][p] + off;
                                } else if (grp_piv_slot[g] == s) {
                                    slot_ptrs[s - 1u] = loc_all + static_cast<std::size_t>(grp_to_mg[g] * 8u + p) * s_str;
                                }
                            }
                            uint8_t* const bdst = b_rhs + static_cast<std::size_t>(g * U + kp) * s_str;
                            fast_gf32_tr_rawb_strip(kt, is_all_sym, true, slot_ptrs, bdst, tmp3, len);
                        }
                    }
                } else if (all_hi4) {
                    /* Direct write into a_rhs[p][k] + extra8 single-read slots 4..7 (0 moore_scale_kb8_split!). */
                    uint8_t* p47[4];
                    uint32_t un_idx = 0u;
                    for (uint32_t j = 4u; j < 8u; ++j) {
                        const uint8_t kj = sel_k_of_p[j];
                        if (kj != 255u) {
                            p47[j - 4u] = a_rhs + static_cast<std::size_t>(p * U + kj) * s_str;
                        } else {
                            p47[j - 4u] = sc_base + static_cast<std::size_t>(un_idx++) * s_str;
                        }
                    }
                    uint8_t* q4[4] = {sc_base + 4u * s_str, sc_base + 5u * s_str, sc_base + 6u * s_str, sc_base + 7u * s_str};
                    uint8_t* extra8[8];
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        extra8[i] = sc_base + static_cast<std::size_t>(8u + i) * s_str;
                    }
                    uint8_t* tmp3[3] = {extra8[0], extra8[1], extra8[2]};
                    moore64_eval_hi4_strip(kt, is_all_sym, true, terms, n_terms, p47, q4, tmp3, extra8, len);
                    if (!is_all_sym) {
                        for (uint32_t k = 0u; k < U; ++k) {
                            const uint32_t j = sel_j[k];
                            const uint32_t ext_g = plan->k + plan->l + j;
                            kt.xor_acc(a_rhs + static_cast<std::size_t>(p * U + k) * s_str, avail_pkt[ext_g][p] + off, len);
                        }
                    }
                    if (kp != 255u) {
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            const uint8_t* slot_ptrs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
                            for (uint32_t s = 1u; s < n_g; ++s) {
                                const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                                if (!is_erased[ext_nd]) {
                                    slot_ptrs[s - 1u] = avail_pkt[ext_nd][p] + off;
                                } else if (grp_piv_slot[g] == s) {
                                    slot_ptrs[s - 1u] = loc_all + static_cast<std::size_t>(grp_to_mg[g] * 8u + p) * s_str;
                                }
                            }
                            uint8_t* const bdst = b_rhs + static_cast<std::size_t>(g * U + kp) * s_str;
                            fast_gf32_tr_rawb_strip(kt, is_all_sym, true, slot_ptrs, bdst, tmp3, len);
                        }
                    }
                } else {
                    uint8_t* p8[8];
                    uint32_t un_idx = 0u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint8_t kj = sel_k_of_p[j];
                        if (kj != 255u) {
                            p8[j] = a_rhs + static_cast<std::size_t>(p * U + kj) * s_str;
                        } else {
                            p8[j] = sc_base + static_cast<std::size_t>(un_idx++) * s_str;
                        }
                    }
                    uint8_t* q8[8];
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        q8[j] = sc_base + static_cast<std::size_t>(8u + j) * s_str;
                    }
                    uint8_t* tmp3[3] = {sc_base + 16u * s_str, sc_base + 17u * s_str, sc_base + 18u * s_str};
                    moore64_eval_all8_strip(kt, is_all_sym, true, terms, n_terms, p8, q8, tmp3, len);
                    if (!is_all_sym) {
                        for (uint32_t k = 0u; k < U; ++k) {
                            const uint32_t j = sel_j[k];
                            const uint32_t ext_g = plan->k + plan->l + j;
                            kt.xor_acc(a_rhs + static_cast<std::size_t>(p * U + k) * s_str, avail_pkt[ext_g][p] + off, len);
                        }
                    }
                    if (kp != 255u) {
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            const uint8_t* slot_ptrs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
                            for (uint32_t s = 1u; s < n_g; ++s) {
                                const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                                if (!is_erased[ext_nd]) {
                                    slot_ptrs[s - 1u] = avail_pkt[ext_nd][p] + off;
                                } else if (grp_piv_slot[g] == s) {
                                    slot_ptrs[s - 1u] = loc_all + static_cast<std::size_t>(grp_to_mg[g] * 8u + p) * s_str;
                                }
                            }
                            uint8_t* const bdst = b_rhs + static_cast<std::size_t>(g * U + kp) * s_str;
                            fast_gf32_tr_rawb_strip(kt, is_all_sym, true, slot_ptrs, bdst, tmp3, len);
                        }
                    }
                }
            }
        }

        /* SUB-PASS 2 (100% L2-hot!): Solve non-multi-group packets t! */
        for (uint32_t t = 0u; t < h; ++t) {
            if (grp_to_mg[t] != 255u) {
                continue;
            }
            const uint8_t yk_sl = yk_slot_of_t[t];
            const uint8_t* a_in[8];
            const uint8_t* b_in[8];
            uint8_t* out_u[8];
            for (uint32_t k = 0u; k < U; ++k) {
                a_in[k]  = a_rhs + static_cast<std::size_t>(t * U + k) * s_str;
                b_in[k]  = b_rhs + static_cast<std::size_t>(t * U + k) * s_str;
                out_u[k] = out_recovered[out_idx_of[unk_nodes[k].ext_nd]] + static_cast<std::size_t>(t) * pkt_b + off;
            }
            if (plan->base_field_bits == 16u) {
                kt.gf16_matvec(minv_a16, U, U, a_in, out_u, len, false);
                kt.gf16_matvec(minv16, U, U, b_in, za_ptrs, len, false);
            } else {
                bulk_gf256_scale_matvec(kt, minv_a32, U, U, a_in, out_u, len, false);
                bulk_gf256_scale_matvec(kt, minv_b, U, U, b_in, za_ptrs, len, false);
            }
            for (uint32_t ui = 0u; ui < U; ++ui) {
                bulk_tr_mul_z_add(plan, kt, out_u[ui], za_ptrs[ui], 1u, len, tmp_a, tmp_b, tmp_c);
            }

            if (yk_sl != 255u) {
                for (uint32_t m = 0u; m < mg_cnt; ++m) {
                    const uint32_t gm = multi_grps[m];
                    const uint8_t* yin[8];
                    uint16_t yc16[8];
                    uint32_t yc32[8];
                    uint32_t ycnt = 0u;
                    for (uint32_t ui = 0u; ui < U; ++ui) {
                        if (unk_nodes[ui].g == gm && db_u[ui] != 0u) {
                            yin[ycnt]  = out_u[ui];
                            yc16[ycnt] = static_cast<uint16_t>(db_u[ui]);
                            yc32[ycnt] = db_u[ui];
                            ++ycnt;
                        }
                    }
                    uint8_t* ydst = yk_base + static_cast<std::size_t>(m * yk_t_cnt + yk_sl) * s_str;
                    if (ycnt == 0u) {
                        std::memset(ydst, 0, len);
                    } else if (plan->base_field_bits == 16u) {
                        kt.gf16_lincomb(ydst, yin, yc16, ycnt, len, false);
                    } else {
                        bulk_gf256_scale_matvec(kt, yc32, 1u, ycnt, yin, &ydst, len, false);
                    }
                }
            }

            for (uint32_t m = 0u; m < mg_cnt; ++m) {
                const uint32_t g = multi_grps[m];
                const uint32_t piv_ext = group_slot_to_ext(plan, g, grp_piv_slot[g]);
                const uint32_t oi = out_idx_of[piv_ext];
                const uint8_t* psrcs[10];
                psrcs[0] = loc_all + static_cast<std::size_t>(m * h + t) * s_str;
                std::size_t pcnt = 1u;
                for (uint32_t ui = 0u; ui < U; ++ui) {
                    if (unk_nodes[ui].g == g) {
                        psrcs[pcnt++] = out_u[ui];
                    }
                }
                kt.xor_multi_region(out_recovered[oi] + static_cast<std::size_t>(t) * pkt_b + off,
                                    psrcs, pcnt, len, false);
            }
        }

        /* SUB-PASS 3 (100% L2-hot!): Coupled multi-group packets gc + Schur inverse + final pivots! */
        for (uint32_t c = 0u; c < mg_cnt; ++c) {
            const uint32_t gc = multi_grps[c];
            const uint8_t* a_in[8];
            const uint8_t* b_in[8];
            uint8_t* out_u[8];
            for (uint32_t k = 0u; k < U; ++k) {
                const uint32_t j = sel_j[k];
                uint8_t* const bp = b_rhs + static_cast<std::size_t>(gc * U + k) * s_str;
                if (yk_slot_of_t[j] != 255u) {
                    kt.xor_acc(bp, yk_base + static_cast<std::size_t>(c * yk_t_cnt + yk_slot_of_t[j]) * s_str, len);
                }
                a_in[k]  = a_rhs + static_cast<std::size_t>(gc * U + k) * s_str;
                b_in[k]  = bp;
                out_u[k] = out_recovered[out_idx_of[unk_nodes[k].ext_nd]] + static_cast<std::size_t>(gc) * pkt_b + off;
            }
            if (plan->base_field_bits == 16u) {
                kt.gf16_matvec(minv_a16, U, U, a_in, out_u, len, false);
                kt.gf16_matvec(minv16, U, U, b_in, za_ptrs, len, false);
            } else {
                bulk_gf256_scale_matvec(kt, minv_a32, U, U, a_in, out_u, len, false);
                bulk_gf256_scale_matvec(kt, minv_b, U, U, b_in, za_ptrs, len, false);
            }
            for (uint32_t ui = 0u; ui < U; ++ui) {
                bulk_tr_mul_z_add(plan, kt, out_u[ui], za_ptrs[ui], 1u, len, tmp_a, tmp_b, tmp_c);
            }
            if (schur_decoupled) {
                /* Zero Schur coupling (pmg == 0): out_u is ALREADY final — immediately recover pivots! */
                for (uint32_t m = 0u; m < mg_cnt; ++m) {
                    const uint32_t g = multi_grps[m];
                    const uint32_t piv_ext = group_slot_to_ext(plan, g, grp_piv_slot[g]);
                    const uint32_t oi = out_idx_of[piv_ext];
                    const uint8_t* psrcs[10];
                    psrcs[0] = loc_all + static_cast<std::size_t>(m * h + gc) * s_str;
                    std::size_t pcnt = 1u;
                    for (uint32_t ui = 0u; ui < U; ++ui) {
                        if (unk_nodes[ui].g == g) {
                            psrcs[pcnt++] = out_u[ui];
                        }
                    }
                    kt.xor_multi_region(out_recovered[oi] + static_cast<std::size_t>(gc) * pkt_b + off,
                                        psrcs, pcnt, len, false);
                }
                continue;
            }
            const uint8_t cf = f_of_mg[c];
            if (cf == 255u) {
                continue;
            }
            for (uint32_t r = 0u; r < mg_cnt; ++r) {
                const uint32_t gr = multi_grps[r];
                const uint8_t* cin[8];
                uint16_t cc16[8];
                uint32_t cc32[8];
                uint32_t ccnt = 0u;
                for (uint32_t ui = 0u; ui < U; ++ui) {
                    if (unk_nodes[ui].g == gr && db_u[ui] != 0u) {
                        cin[ccnt]  = out_u[ui];
                        cc16[ccnt] = static_cast<uint16_t>(db_u[ui]);
                        cc32[ccnt] = db_u[ui];
                        ++ccnt;
                    }
                }
                uint8_t* cdst = c_buf + static_cast<std::size_t>(r * f_cnt + cf) * s_str;
                if (ccnt == 0u) {
                    std::memset(cdst, 0, len);
                } else if (plan->base_field_bits == 16u) {
                    kt.gf16_lincomb(cdst, cin, cc16, ccnt, len, false);
                } else {
                    bulk_gf256_scale_matvec(kt, cc32, 1u, ccnt, cin, &cdst, len, false);
                }
            }
        }

        if (schur_decoupled) {
            continue;
        }

        /* Step 4: Apply pre-expanded f^2 x f^2 Schur inverse (0 matrix rebuilds for f_cnt <= 2!). */
        if (plan->base_field_bits == 16u) {
            if (sdim <= 4u) {
                const std::size_t md = 4u * sdim;
                for (std::size_t toff = 0u; toff < len; ) {
                    const std::size_t trem = len - toff;
                    const std::size_t tb = (trem >= 4096u) ? 4096u : trem;
                    const std::size_t lb = tb / 4u;
                    const uint8_t* sp_in[16];
                    uint8_t* sp_out[16];
                    for (uint32_t i = 0u; i < sdim; ++i) {
                        for (uint32_t l = 0u; l < 4u; ++l) {
                            sp_in[4u * i + l]  = c_ptrs[i] + toff + l * lb;
                            sp_out[4u * i + l] = y_ptrs[i] + toff + l * lb;
                        }
                    }
                    kt.gf16_matvec(sinv_m16, md, md, sp_in, sp_out, lb, false);
                    toff += tb;
                }
            } else {
                bulk_gf64_matvec_elems(kt, sinv64, sdim, sdim, c_ptrs, y_ptrs, len, false);
            }
        } else {
            if (sdim <= 4u) {
                const std::size_t md = 8u * sdim;
                for (std::size_t toff = 0u; toff < len; ) {
                    const std::size_t trem = len - toff;
                    const std::size_t tb = (trem >= 4096u) ? 4096u : trem;
                    const std::size_t lb = tb / 8u;
                    const std::size_t pb = lb / 2u;
                    const uint8_t* sp_in[32];
                    uint8_t* sp_out[32];
                    for (uint32_t i = 0u; i < sdim; ++i) {
                        for (uint32_t l = 0u; l < 8u; ++l) {
                            sp_in[8u * i + l]  = c_ptrs[i] + toff + l * lb;
                            sp_out[8u * i + l] = y_ptrs[i] + toff + l * lb;
                        }
                    }
                    kt.gf32_split_matvec(mat32_sc, md, md, sp_in, sp_out, pb, 1u, false);
                    toff += tb;
                }
            } else {
                bulk_gf256_matvec_elems(kt, sinv256, sdim, sdim, c_ptrs, y_ptrs, len, false, mat32_sc);
            }
        }

        /* Step 5 & 6: Back-substitute c \notin F (when f_cnt < mg_cnt), batched U x f_cnt P_top * y_row + pivots! */
        uint8_t* const y_nonf = y_unk + static_cast<std::size_t>(sdim) * s_str;
        for (uint32_t c = 0u; c < mg_cnt; ++c) {
            const uint32_t gc = multi_grps[c];
            const uint8_t* y_row[4];
            const uint8_t rf = f_of_mg[c];
            if (rf != 255u) {
                for (uint32_t df = 0u; df < f_cnt; ++df) {
                    y_row[df] = y_unk + static_cast<std::size_t>(rf * f_cnt + df) * s_str;
                }
            } else {
                for (uint32_t df = 0u; df < f_cnt; ++df) {
                    uint8_t* const ydst = y_nonf + static_cast<std::size_t>(df) * s_str;
                    std::memcpy(ydst, c_buf + static_cast<std::size_t>(c * f_cnt + df) * s_str, len);
                    const uint8_t* ky_in[4];
                    uint16_t ky_c16[4];
                    uint32_t ky_c32[4];
                    uint32_t ky_cnt = 0u;
                    for (uint32_t df2 = 0u; df2 < f_cnt; ++df2) {
                        const uint32_t kv = k_schur[c][f_idx[df2]];
                        if (kv != 0u) {
                            ky_in[ky_cnt]  = y_unk + static_cast<std::size_t>(df * f_cnt + df2) * s_str;
                            ky_c16[ky_cnt] = static_cast<uint16_t>(kv);
                            ky_c32[ky_cnt] = kv;
                            ++ky_cnt;
                        }
                    }
                    if (ky_cnt > 0u) {
                        if (plan->base_field_bits == 16u) {
                            kt.gf16_lincomb(za_ptrs[0], ky_in, ky_c16, ky_cnt, len, false);
                        } else {
                            bulk_gf256_scale_matvec(kt, ky_c32, 1u, ky_cnt, ky_in, &za_ptrs[0], len, false);
                        }
                        bulk_tr_mul_z_add(plan, kt, ydst, za_ptrs[0], 1u, len, tmp_a, tmp_b, tmp_c);
                    }
                    y_row[df] = ydst;
                }
            }
            if (plan->base_field_bits == 16u) {
                kt.gf16_matvec(pmg16, U, f_cnt, y_row, za_ptrs, len, false);
            } else {
                bulk_gf256_scale_matvec(kt, pmg32, U, f_cnt, y_row, za_ptrs, len, false);
            }
            uint8_t* out_u[8];
            for (uint32_t ui = 0u; ui < U; ++ui) {
                out_u[ui] = out_recovered[out_idx_of[unk_nodes[ui].ext_nd]] + static_cast<std::size_t>(gc) * pkt_b + off;
                bulk_tr_mul_z_add(plan, kt, out_u[ui], za_ptrs[ui], 1u, len, tmp_a, tmp_b, tmp_c);
            }
            for (uint32_t m = 0u; m < mg_cnt; ++m) {
                const uint32_t g = multi_grps[m];
                const uint32_t piv_ext = group_slot_to_ext(plan, g, grp_piv_slot[g]);
                const uint32_t oi = out_idx_of[piv_ext];
                const uint8_t* psrcs[10];
                psrcs[0] = loc_all + static_cast<std::size_t>(m * h + gc) * s_str;
                std::size_t pcnt = 1u;
                for (uint32_t ui = 0u; ui < U; ++ui) {
                    if (unk_nodes[ui].g == g) {
                        psrcs[pcnt++] = out_u[ui];
                    }
                }
                kt.xor_multi_region(out_recovered[oi] + static_cast<std::size_t>(gc) * pkt_b + off,
                                    psrcs, pcnt, len, false);
            }
        }
    }
    return true;
}

LYNX_NOINLINE LynxResult repair_transpose_mode3_fallback(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const bool            is_erased[80],
    const uint32_t        out_idx_of[80],
    const uint8_t*        avail_pkt[80][8],
    const uint32_t        grp_loss_cnt[8],
    const uint32_t        grp_loss_slots[8][10],
    const uint32_t        grp_piv_slot[8],
    const TrUnkNode       unk_nodes[8],
    uint32_t              num_unk_nodes,
    uint8_t* const*       out_recovered,
    std::size_t           pkt_b,
    std::size_t           stride,
    uint8_t*              ws) noexcept {
    const uint32_t h     = plan->r;
    const uint32_t n_g   = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const uint32_t m_unk = num_unk_nodes * h;
    const uint32_t n_eq  = h * h;

    uint8_t* loc_surv = ws;
    uint8_t* rhs_all  = loc_surv + static_cast<std::size_t>(h * h) * stride;
    uint8_t* sub_z    = rhs_all + static_cast<std::size_t>(n_eq) * stride;
    uint8_t* tmp_a    = sub_z + stride;
    uint8_t* tmp_b    = tmp_a + stride;
    uint8_t* tmp_c    = tmp_b + stride;
    uint8_t* mat_area = tmp_c + stride;

    for (uint32_t g = 0u; g < h; ++g) {
        if (grp_piv_slot[g] == 255u) {
            continue;
        }
        for (uint32_t p = 0u; p < h; ++p) {
            const uint8_t* lsrcs[9];
            std::size_t lcnt = 0u;
            for (uint32_t s = 0u; s < n_g; ++s) {
                const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                if (!is_erased[ext_nd]) {
                    lsrcs[lcnt++] = avail_pkt[ext_nd][p];
                }
            }
            kt.xor_multi_region(loc_surv + static_cast<std::size_t>(g * h + p) * stride,
                                lsrcs, lcnt, pkt_b, false);
        }
    }

    for (uint32_t t = 0u; t < h; ++t) {
        const uint8_t* a_in[88];
        uint16_t a_m16[4 * 44];
        uint32_t a_m32[8 * 88];
        uint32_t acnt = 0u;
        if (plan->is_all_symbol == 0u) {
            for (uint32_t j = 0u; j < h; ++j) {
                const uint32_t ext_g = plan->k + plan->l + j;
                if (!is_erased[ext_g]) {
                    a_in[acnt] = avail_pkt[ext_g][t];
                    for (uint32_t r = 0u; r < h; ++r) {
                        const uint32_t v = (r == j) ? plan->tr_d_row[j] : 0u;
                        if (plan->base_field_bits == 16u) {
                            a_m16[r * 44u + acnt] = static_cast<uint16_t>(v);
                        } else {
                            a_m32[r * 88u + acnt] = v;
                        }
                    }
                    ++acnt;
                }
            }
        }
        for (uint32_t g = 0u; g < h; ++g) {
            for (uint32_t s = 1u; s < n_g; ++s) {
                const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                if (!is_erased[ext_nd]) {
                    uint32_t any = 0u;
                    for (uint32_t j = 0u; j < h; ++j) {
                        any |= plan->tr_A_cols[g][s][j];
                    }
                    if (any != 0u) {
                        a_in[acnt] = avail_pkt[ext_nd][t];
                        for (uint32_t j = 0u; j < h; ++j) {
                            if (plan->base_field_bits == 16u) {
                                a_m16[j * 44u + acnt] = static_cast<uint16_t>(plan->tr_A_cols[g][s][j]);
                            } else {
                                a_m32[j * 88u + acnt] = plan->tr_A_cols[g][s][j];
                            }
                        }
                        ++acnt;
                    }
                }
            }
            if (grp_piv_slot[g] != 255u) {
                uint32_t any = 0u;
                for (uint32_t j = 0u; j < h; ++j) {
                    any |= plan->tr_A_cols[g][grp_piv_slot[g]][j];
                }
                if (any != 0u) {
                    a_in[acnt] = loc_surv + static_cast<std::size_t>(g * h + t) * stride;
                    for (uint32_t j = 0u; j < h; ++j) {
                        if (plan->base_field_bits == 16u) {
                            a_m16[j * 44u + acnt] = static_cast<uint16_t>(plan->tr_A_cols[g][grp_piv_slot[g]][j]);
                        } else {
                            a_m32[j * 88u + acnt] = plan->tr_A_cols[g][grp_piv_slot[g]][j];
                        }
                    }
                    ++acnt;
                }
            }
        }
        uint8_t* rhs_t[8];
        for (uint32_t j = 0u; j < h; ++j) {
            rhs_t[j] = rhs_all + static_cast<std::size_t>(j * h + t) * stride;
        }
        if (plan->base_field_bits == 16u) {
            for (uint32_t j = 1u; j < h; ++j) {
                std::memmove(&a_m16[j * acnt], &a_m16[j * 44u], static_cast<std::size_t>(acnt) * sizeof(uint16_t));
            }
            kt.gf16_matvec(a_m16, h, acnt, a_in, rhs_t, pkt_b, false);
        } else {
            for (uint32_t j = 1u; j < h; ++j) {
                std::memmove(&a_m32[j * acnt], &a_m32[j * 88u], static_cast<std::size_t>(acnt) * sizeof(uint32_t));
            }
            bulk_gf256_scale_matvec(kt, a_m32, h, acnt, a_in, rhs_t, pkt_b, false);
        }

        for (uint32_t j = 0u; j < h; ++j) {
            const uint8_t* b_in[10];
            uint16_t b_c16[10];
            uint32_t b_c32[10];
            uint32_t bcnt = 0u;
            for (uint32_t s = 1u; s < n_g; ++s) {
                const uint32_t ext_nd = group_slot_to_ext(plan, t, s);
                if (!is_erased[ext_nd] && plan->tr_raw_b[t][s] != 0u) {
                    b_in[bcnt]  = avail_pkt[ext_nd][j];
                    b_c16[bcnt] = static_cast<uint16_t>(plan->tr_raw_b[t][s]);
                    b_c32[bcnt] = plan->tr_raw_b[t][s];
                    ++bcnt;
                }
            }
            if (grp_piv_slot[t] != 255u && plan->tr_raw_b[t][grp_piv_slot[t]] != 0u) {
                b_in[bcnt]  = loc_surv + static_cast<std::size_t>(t * h + j) * stride;
                b_c16[bcnt] = static_cast<uint16_t>(plan->tr_raw_b[t][grp_piv_slot[t]]);
                b_c32[bcnt] = plan->tr_raw_b[t][grp_piv_slot[t]];
                ++bcnt;
            }
            if (bcnt > 0u) {
                if (plan->base_field_bits == 16u) {
                    kt.gf16_lincomb(sub_z, b_in, b_c16, bcnt, pkt_b, false);
                } else {
                    bulk_gf256_scale_matvec(kt, b_c32, 1u, bcnt, b_in, &sub_z, pkt_b, false);
                }
                bulk_tr_mul_z_add(plan, kt, rhs_t[j], sub_z, 1u, pkt_b, tmp_a, tmp_b, tmp_c);
            }
        }
    }

    uint32_t sel_rows[64];
    if (plan->base_field_bits == 16u) {
        Gf64Elem m_full[16 * 16];
        Gf64Elem m_work[16 * 16];
        Gf64Elem m_sq[16 * 16];
        Gf64Elem m_inv[16 * 16];
        for (uint32_t i = 0u; i < n_eq * m_unk; ++i) {
            m_full[i] = gf64_zero();
        }
        for (uint32_t j = 0u; j < h; ++j) {
            for (uint32_t t = 0u; t < h; ++t) {
                const uint32_t eq = j * h + t;
                for (uint32_t ui = 0u; ui < num_unk_nodes; ++ui) {
                    const TrUnkNode& un = unk_nodes[ui];
                    if (un.is_global) {
                        if (un.slot == j) {
                            const uint32_t col = ui * h + t;
                            m_full[eq * m_unk + col] = gf64_add(
                                m_full[eq * m_unk + col],
                                gf64_scale_b(static_cast<uint16_t>(plan->tr_d_row[j]), gf64_one()));
                        }
                    } else {
                        const uint32_t da = plan->tr_A_cols[un.g][un.slot][j] ^ plan->tr_A_cols[un.g][un.piv_slot][j];
                        if (da != 0u) {
                            const uint32_t col = ui * h + t;
                            m_full[eq * m_unk + col] = gf64_add(
                                m_full[eq * m_unk + col],
                                gf64_scale_b(static_cast<uint16_t>(da), gf64_one()));
                        }
                        if (un.g == t) {
                            const uint32_t db = plan->tr_raw_b[t][un.slot] ^ plan->tr_raw_b[t][un.piv_slot];
                            if (db != 0u) {
                                const uint32_t col = ui * h + j;
                                m_full[eq * m_unk + col] = gf64_add(
                                    m_full[eq * m_unk + col],
                                    gf64_scale_b(static_cast<uint16_t>(db), gf64_z()));
                            }
                        }
                    }
                }
            }
        }
        if (m_unk == n_eq) {
            for (uint32_t r = 0u; r < m_unk; ++r) {
                sel_rows[r] = r;
            }
            std::memcpy(m_sq, m_full, static_cast<std::size_t>(m_unk * m_unk) * sizeof(Gf64Elem));
        } else {
            std::memcpy(m_work, m_full, static_cast<std::size_t>(n_eq * m_unk) * sizeof(Gf64Elem));
            uint32_t row_id[16];
            for (uint32_t r = 0u; r < n_eq; ++r) {
                row_id[r] = r;
            }
            uint32_t cur_r = 0u;
            for (uint32_t col = 0u; col < m_unk; ++col) {
                uint32_t piv = cur_r;
                while (piv < n_eq && gf64_is_zero(m_work[piv * m_unk + col])) {
                    ++piv;
                }
                if (piv == n_eq) {
                    return LYNX_UNCORRECTABLE;
                }
                if (piv != cur_r) {
                    const uint32_t tr = row_id[cur_r];
                    row_id[cur_r]     = row_id[piv];
                    row_id[piv]       = tr;
                    for (uint32_t c = col; c < m_unk; ++c) {
                        const Gf64Elem te = m_work[cur_r * m_unk + c];
                        m_work[cur_r * m_unk + c] = m_work[piv * m_unk + c];
                        m_work[piv * m_unk + c]   = te;
                    }
                }
                const Gf64Elem iv = gf64_inv(m_work[cur_r * m_unk + col]);
                for (uint32_t r = cur_r + 1u; r < n_eq; ++r) {
                    if (gf64_is_zero(m_work[r * m_unk + col])) {
                        continue;
                    }
                    const Gf64Elem f = gf64_mul(m_work[r * m_unk + col], iv);
                    for (uint32_t c = col; c < m_unk; ++c) {
                        if (!gf64_is_zero(m_work[cur_r * m_unk + c])) {
                            m_work[r * m_unk + c] = gf64_add(m_work[r * m_unk + c], gf64_mul(f, m_work[cur_r * m_unk + c]));
                        }
                    }
                }
                sel_rows[cur_r] = row_id[cur_r];
                ++cur_r;
            }
            for (uint32_t r = 0u; r < m_unk; ++r) {
                std::memcpy(&m_sq[r * m_unk], &m_full[sel_rows[r] * m_unk], static_cast<std::size_t>(m_unk) * sizeof(Gf64Elem));
            }
        }
        if (!mat_inv_gf64(m_sq, m_inv, m_unk)) {
            return LYNX_UNCORRECTABLE;
        }
        const uint8_t* in_rhs[16];
        uint8_t* out_u[16];
        for (uint32_t r = 0u; r < m_unk; ++r) {
            in_rhs[r] = rhs_all + static_cast<std::size_t>(sel_rows[r]) * stride;
        }
        for (uint32_t ui = 0u; ui < num_unk_nodes; ++ui) {
            const uint32_t oi = out_idx_of[unk_nodes[ui].ext_nd];
            for (uint32_t p = 0u; p < h; ++p) {
                uint8_t* dst_p = out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b;
                out_u[ui * h + p] = dst_p;
                avail_pkt[unk_nodes[ui].ext_nd][p] = dst_p;
            }
        }
        bulk_gf64_matvec_elems(kt, m_inv, m_unk, m_unk, in_rhs, out_u, pkt_b, false);
    } else {
        Gf256Elem* m_full = start_gf256_array(mat_area, 64u * 64u);
        Gf256Elem* m_work = start_gf256_array(mat_area + 64u * 64u * sizeof(Gf256Elem), 64u * 64u);
        Gf256Elem* m_inv  = start_gf256_array(mat_area + 2u * 64u * 64u * sizeof(Gf256Elem), 64u * 64u);
        for (uint32_t i = 0u; i < n_eq * m_unk; ++i) {
            m_full[i] = gf256_zero();
        }
        for (uint32_t j = 0u; j < h; ++j) {
            for (uint32_t t = 0u; t < h; ++t) {
                const uint32_t eq = j * h + t;
                for (uint32_t ui = 0u; ui < num_unk_nodes; ++ui) {
                    const TrUnkNode& un = unk_nodes[ui];
                    if (un.is_global) {
                        if (un.slot == j) {
                            const uint32_t col = ui * h + t;
                            m_full[eq * m_unk + col] = gf256_add(
                                m_full[eq * m_unk + col],
                                gf256_scale_b(plan->tr_d_row[j], gf256_one()));
                        }
                    } else {
                        const uint32_t da = plan->tr_A_cols[un.g][un.slot][j] ^ plan->tr_A_cols[un.g][un.piv_slot][j];
                        if (da != 0u) {
                            const uint32_t col = ui * h + t;
                            m_full[eq * m_unk + col] = gf256_add(
                                m_full[eq * m_unk + col],
                                gf256_scale_b(da, gf256_one()));
                        }
                        if (un.g == t) {
                            const uint32_t db = plan->tr_raw_b[t][un.slot] ^ plan->tr_raw_b[t][un.piv_slot];
                            if (db != 0u) {
                                const uint32_t col = ui * h + j;
                                m_full[eq * m_unk + col] = gf256_add(
                                    m_full[eq * m_unk + col],
                                    gf256_scale_b(db, gf256_z()));
                            }
                        }
                    }
                }
            }
        }
        if (m_unk == n_eq) {
            for (uint32_t r = 0u; r < m_unk; ++r) {
                sel_rows[r] = r;
            }
            std::memcpy(m_work, m_full, static_cast<std::size_t>(m_unk * m_unk) * sizeof(Gf256Elem));
        } else {
            std::memcpy(m_work, m_full, static_cast<std::size_t>(n_eq * m_unk) * sizeof(Gf256Elem));
            uint32_t row_id[64];
            for (uint32_t r = 0u; r < n_eq; ++r) {
                row_id[r] = r;
            }
            uint32_t cur_r = 0u;
            for (uint32_t col = 0u; col < m_unk; ++col) {
                uint32_t piv = cur_r;
                while (piv < n_eq && gf256_is_zero(m_work[piv * m_unk + col])) {
                    ++piv;
                }
                if (piv == n_eq) {
                    return LYNX_UNCORRECTABLE;
                }
                if (piv != cur_r) {
                    const uint32_t tr = row_id[cur_r];
                    row_id[cur_r]     = row_id[piv];
                    row_id[piv]       = tr;
                    for (uint32_t c = col; c < m_unk; ++c) {
                        const Gf256Elem te = m_work[cur_r * m_unk + c];
                        m_work[cur_r * m_unk + c] = m_work[piv * m_unk + c];
                        m_work[piv * m_unk + c]   = te;
                    }
                }
                const Gf256Elem iv = gf256_inv(m_work[cur_r * m_unk + col]);
                for (uint32_t r = cur_r + 1u; r < n_eq; ++r) {
                    if (gf256_is_zero(m_work[r * m_unk + col])) {
                        continue;
                    }
                    const Gf256Elem f = gf256_mul(m_work[r * m_unk + col], iv);
                    for (uint32_t c = col; c < m_unk; ++c) {
                        if (!gf256_is_zero(m_work[cur_r * m_unk + c])) {
                            m_work[r * m_unk + c] = gf256_add(m_work[r * m_unk + c], gf256_mul(f, m_work[cur_r * m_unk + c]));
                        }
                    }
                }
                sel_rows[cur_r] = row_id[cur_r];
                ++cur_r;
            }
            for (uint32_t r = 0u; r < m_unk; ++r) {
                std::memcpy(&m_work[r * m_unk], &m_full[sel_rows[r] * m_unk], static_cast<std::size_t>(m_unk) * sizeof(Gf256Elem));
            }
        }
        if (!mat_inv_gf256(m_work, m_inv, m_unk)) {
            return LYNX_UNCORRECTABLE;
        }
        const uint8_t* in_rhs[64];
        uint8_t* out_u[64];
        for (uint32_t r = 0u; r < m_unk; ++r) {
            in_rhs[r] = rhs_all + static_cast<std::size_t>(sel_rows[r]) * stride;
        }
        for (uint32_t ui = 0u; ui < num_unk_nodes; ++ui) {
            const uint32_t oi = out_idx_of[unk_nodes[ui].ext_nd];
            for (uint32_t p = 0u; p < h; ++p) {
                uint8_t* dst_p = out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b;
                out_u[ui * h + p] = dst_p;
                avail_pkt[unk_nodes[ui].ext_nd][p] = dst_p;
            }
        }
        uint32_t* mat32_sc = start_u32_array(mat_area, 4096u);
        bulk_gf256_matvec_elems(kt, m_inv, m_unk, m_unk, in_rhs, out_u, pkt_b, false, mat32_sc);
    }

    for (uint32_t g = 0u; g < h; ++g) {
        if (grp_piv_slot[g] == 255u) {
            continue;
        }
        const uint32_t piv_ext = group_slot_to_ext(plan, g, grp_piv_slot[g]);
        const uint32_t oi      = out_idx_of[piv_ext];
        for (uint32_t p = 0u; p < h; ++p) {
            const uint8_t* psrcs[10];
            psrcs[0] = loc_surv + static_cast<std::size_t>(g * h + p) * stride;
            std::size_t pcnt = 1u;
            for (uint32_t i = 1u; i < grp_loss_cnt[g]; ++i) {
                const uint32_t nonpiv_ext = group_slot_to_ext(plan, g, grp_loss_slots[g][i]);
                psrcs[pcnt++] = avail_pkt[nonpiv_ext][p];
            }
            kt.xor_multi_region(out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b, psrcs, pcnt, pkt_b, false);
        }
    }
    return LYNX_SUCCESS;
}


/*
 * L2 + P2: Direct 4 KiB-strip reconstructor for 1..h erased global parities on D32 (1005) & D64 (1007).
 *   - Uses <= 32 * 4 KiB = 128 KiB of workspace (deleting 80+ MiB stage_need in lrc_arena.cpp!).
 *   - Evaluates ONLY the erased global rows j (1x32..4x32 gf16_matvec on D32; hi4 4-row butterfly on D64
 *     whenever all erased globals have j >= 4, e.g. node 79!) and evaluates L_mat[0..h-1][j] ONLY on
 *     the erased packet indices u == j (8x fewer rawb calls on single-global repair!).
 */
LYNX_NOINLINE void repair_transpose_erased_globals_pkts(
    const LrcPlan*     plan,
    const KernelTable& kt,
    const uint8_t*     avail_pkt[80][8],
    uint8_t* const     out_glob[8], /* non-null iff global parity j is erased */
    std::size_t        pkt_b,
    uint8_t*           ws) noexcept {
    const uint32_t h   = plan->r;
    const uint32_t n_g = 9u; /* D32 / D64 have is_all_symbol == 0 */
    uint32_t er_j[8];
    uint32_t n_er = 0u;
    bool all_hi4  = true;
    for (uint32_t j = 0u; j < h; ++j) {
        if (out_glob[j] != nullptr) {
            er_j[n_er++] = j;
            if (j < 4u) {
                all_hi4 = false;
            }
        }
    }
    if (n_er == 0u) {
        return;
    }

    uint32_t dj_inv[8];
    for (uint32_t j = 0u; j < h; ++j) {
        dj_inv[j] = base_inv_u32(plan->base_field_bits, plan->tr_d_row[j]);
    }
    uint32_t grp_nd[8][8];
    for (uint32_t g = 0u; g < h; ++g) {
        for (uint32_t s = 1u; s < n_g; ++s) {
            grp_nd[g][s - 1u] = group_slot_to_ext(plan, g, s);
        }
    }

    uint16_t mat16[4 * 32];
    uint32_t mat32_er[2 * 64];
    if (plan->base_field_bits == 16u) {
        for (uint32_t r = 0u; r < n_er; ++r) {
            const uint32_t j = er_j[r];
            for (uint32_t d = 0u; d < 32u; ++d) {
                mat16[r * 32u + d] = static_cast<uint16_t>(plan->c32[j][d]);
            }
        }
    } else if (n_er <= 2u) {
        for (uint32_t r = 0u; r < n_er; ++r) {
            std::memcpy(&mat32_er[r * 64u], plan->c32[er_j[r]], 64u * sizeof(uint32_t));
        }
    }

    static constexpr std::size_t kStrip = 4096u;
    const std::size_t s_str = round_up_64((pkt_b < kStrip) ? pkt_b : kStrip);
    uint8_t* sc_p   = ws;                     /* 8 * s_str */
    uint8_t* q_tmp  = sc_p  + 8u * s_str;     /* 8 * s_str */
    uint8_t* extra8 = q_tmp + 8u * s_str;     /* 8 * s_str */
    uint8_t* l_col  = extra8 + 8u * s_str;    /* 8 * s_str (total 32 * s_str <= 128 KiB!) */

    for (std::size_t off = 0u; off < pkt_b; off += kStrip) {
        const std::size_t rem = pkt_b - off;
        const std::size_t len = (rem < kStrip) ? rem : kStrip;

        /* 1. Compute ord_P[j][t] directly into out_glob[j] + t * pkt_b + off for t = 0..h-1! */
        for (uint32_t t = 0u; t < h; ++t) {
            const std::size_t pkt_off = static_cast<std::size_t>(t) * pkt_b + off;
            if (plan->base_field_bits == 16u) {
                const uint8_t* in32[32];
                for (uint32_t d = 0u; d < 32u; ++d) {
                    in32[d] = avail_pkt[d][t] + off;
                }
                uint8_t* out_er[4];
                for (uint32_t r = 0u; r < n_er; ++r) {
                    out_er[r] = out_glob[er_j[r]] + pkt_off;
                }
                kt.gf16_matvec(mat16, n_er, 32u, in32, out_er, len, false);
            } else if (n_er <= 2u) {
                const uint8_t* in64[64];
                for (uint32_t d = 0u; d < 64u; ++d) {
                    in64[d] = avail_pkt[d][t] + off;
                }
                uint8_t* out_er[2];
                for (uint32_t r = 0u; r < n_er; ++r) {
                    out_er[r] = out_glob[er_j[r]] + pkt_off;
                }
                bulk_gf256_scale_matvec(kt, mat32_er, n_er, 64u, in64, out_er, len, false);
            } else {
                Moore64Term terms[64];
                for (uint32_t d = 0u; d < 64u; ++d) {
                    terms[d] = {avail_pkt[d][t] + off, static_cast<uint8_t>(d >> 3u), static_cast<uint8_t>(d & 7u)};
                }
                if (all_hi4) {
                    uint8_t* p47[4];
                    uint32_t un = 0u;
                    for (uint32_t j = 4u; j < 8u; ++j) {
                        p47[j - 4u] = (out_glob[j] != nullptr) ? (out_glob[j] + pkt_off) : (sc_p + static_cast<std::size_t>(un++) * s_str);
                    }
                    uint8_t* q4[4] = {q_tmp + 0u * s_str, q_tmp + 1u * s_str, q_tmp + 2u * s_str, q_tmp + 3u * s_str};
                    uint8_t* ex8[8];
                    for (uint32_t i = 0u; i < 8u; ++i) ex8[i] = extra8 + static_cast<size_t>(i) * s_str;
                    uint8_t* tmp3[3] = {ex8[0], ex8[1], ex8[2]};
                    moore64_eval_hi4_strip(kt, false, true, terms, 64u, p47, q4, tmp3, ex8, len);
                } else {
                    uint8_t* p8[8];
                    uint32_t un = 0u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        p8[j] = (out_glob[j] != nullptr) ? (out_glob[j] + pkt_off) : (sc_p + static_cast<std::size_t>(un++) * s_str);
                    }
                    uint8_t* q8[8];
                    for (uint32_t j = 0u; j < 8u; ++j) q8[j] = q_tmp + static_cast<size_t>(j) * s_str;
                    uint8_t* tmp3[3] = {extra8 + 0u * s_str, extra8 + 1u * s_str, extra8 + 2u * s_str};
                    moore64_eval_all8_strip(kt, false, true, terms, 64u, p8, q8, tmp3, len);
                }
            }
        }

        /* 2. For ONLY each erased global j = er_j[r], evaluate L_mat[0..h-1][j] on packet u == j and fold z * dj_inv[j]! */
        uint8_t* tmp_a = extra8 + 0u * s_str;
        uint8_t* tmp_b = extra8 + 1u * s_str;
        uint8_t* tmp_c = extra8 + 2u * s_str;
        for (uint32_t r = 0u; r < n_er; ++r) {
            const uint32_t j = er_j[r];
            if (plan->base_field_bits == 16u) {
                const uint8_t* grp_ptrs[4][9] = {};
                for (uint32_t g = 0u; g < 4u; ++g) {
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        grp_ptrs[g][i] = avail_pkt[8u * g + i][j] + off;
                    }
                }
                uint8_t* p_dummy[4] = {sc_p + 0u * s_str, sc_p + 1u * s_str, sc_p + 2u * s_str, sc_p + 3u * s_str};
                uint8_t* q_dummy[4] = {q_tmp + 0u * s_str, q_tmp + 1u * s_str, q_tmp + 2u * s_str, q_tmp + 3u * s_str};
                uint8_t* out_l4[4]  = {l_col + 0u * s_str, l_col + 1u * s_str, l_col + 2u * s_str, l_col + 3u * s_str};
                uint8_t* eo4[4]     = {extra8 + 0u * s_str, extra8 + 1u * s_str, extra8 + 2u * s_str, extra8 + 3u * s_str};
                moore32_group_eval_strip(kt, false, grp_ptrs, p_dummy, out_l4, q_dummy, eo4, nullptr, len);
            } else {
                uint8_t* tmp3[3] = {sc_p + 0u * s_str, sc_p + 1u * s_str, sc_p + 2u * s_str};
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const uint8_t* slot_ptrs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        slot_ptrs[i] = avail_pkt[grp_nd[g][i]][j] + off;
                    }
                    fast_gf32_tr_rawb_strip(kt, false, true, slot_ptrs, l_col + static_cast<size_t>(g) * s_str, tmp3, len);
                }
            }
            for (uint32_t t = 0u; t < h; ++t) {
                bulk_tr_mul_z_add(
                    plan, kt,
                    out_glob[j] + static_cast<std::size_t>(t) * pkt_b + off,
                    l_col + static_cast<size_t>(t) * s_str,
                    dj_inv[j], len, tmp_a, tmp_b, tmp_c);
            }
        }
    }
}

LYNX_NOINLINE LynxResult repair_transpose_l4_double_loss(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           pkt_b,
    const uint32_t        l4_mg[8],
    const uint32_t        l4_piv[8],
    const uint32_t        l4_unk[8],
    uint32_t              b,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    const uint32_t h          = plan->r;
    const uint32_t n_g        = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const bool     is_all_sym = (plan->is_all_symbol != 0u);
    const uint32_t sdim       = b * b;

    uint32_t out_idx_of[80];
    for (uint32_t i = 0u; i < 80u; ++i) {
        out_idx_of[i] = 255u;
    }
    for (uint32_t i = 0u; i < rp.erased_count; ++i) {
        out_idx_of[rp.erased_nodes[i]] = i;
    }

    bool     in_mg[8]   = {};
    uint8_t  grp_to_m[8];
    for (uint32_t g = 0u; g < 8u; ++g) {
        grp_to_m[g] = 255u;
    }
    uint32_t piv_oi[8];
    uint32_t unk_oi[8];
    uint32_t da[8][8];
    uint32_t db[8];
    for (uint32_t m = 0u; m < b; ++m) {
        const uint32_t g = l4_mg[m];
        in_mg[g]    = true;
        grp_to_m[g] = static_cast<uint8_t>(m);
        piv_oi[m]   = out_idx_of[group_slot_to_ext(plan, g, l4_piv[m])];
        unk_oi[m]   = out_idx_of[group_slot_to_ext(plan, g, l4_unk[m])];
        db[m]       = plan->tr_raw_b[g][l4_unk[m]] ^ plan->tr_raw_b[g][l4_piv[m]];
        if (db[m] == 0u) {
            return LYNX_UNCORRECTABLE;
        }
        for (uint32_t j = 0u; j < h; ++j) {
            da[m][j] = plan->tr_A_cols[g][l4_unk[m]][j] ^ plan->tr_A_cols[g][l4_piv[m]][j];
        }
    }

    /* Choose strip_b fitting (2*b*h + 2*h + 4) * s_stride + mat_bytes <= ws_bytes */
    const std::size_t mat_bytes = (plan->base_field_bits == 32u)
        ? (2u * 64u * 64u * sizeof(Gf256Elem) + 4096u * sizeof(uint32_t))
        : 0u;
    const std::size_t n_slots = static_cast<std::size_t>(2u * b * h + 2u * h + 4u);
    /* BG-LX-01: Never split 4096 B split-planar GF(2^64)/GF(2^256) sectors into 2048 B sub-strips! */
    const std::size_t strip_b = (pkt_b < 4096u) ? pkt_b : 4096u;
    const std::size_t s_stride = round_up_64(strip_b);
    if (n_slots * s_stride + mat_bytes > ws_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t* const loc_ab    = ws;
    uint8_t* const rv_base   = loc_ab + static_cast<std::size_t>(b * h) * s_stride;
    uint8_t* const sub_z_m   = rv_base + static_cast<std::size_t>(b * h) * s_stride;
    uint8_t* const q_tmp     = sub_z_m + static_cast<std::size_t>(h) * s_stride;
    uint8_t* const tmp_a     = q_tmp + static_cast<std::size_t>(h) * s_stride;
    uint8_t* const tmp_b     = tmp_a + s_stride;
    uint8_t* const tmp_c     = tmp_b + s_stride;
    uint8_t* const tmp_d     = tmp_c + s_stride;
    uint8_t* const mat_area  = tmp_d + s_stride;

    /* Pre-invert b^2 x b^2 coupled system M_coupled & z_db_inv[0..b-1] ONCE before strip loop! */
    Gf64Elem  m_inv64[16 * 16];
    uint16_t  minv_m16[16 * 16];
    uint16_t  z_db_inv_m16[4][16];
    uint32_t  z_db_inv_m32[8][64];
    Gf256Elem* m_inv256  = nullptr;
    uint32_t*  mat32_sc  = nullptr;

    if (plan->base_field_bits == 16u) {
        Gf64Elem m_sq64[16 * 16];
        for (uint32_t i = 0u; i < sdim * sdim; ++i) {
            m_sq64[i] = gf64_zero();
        }
        for (uint32_t r = 0u; r < b; ++r) {
            const uint32_t j = l4_mg[r];
            for (uint32_t m = 0u; m < b; ++m) {
                const uint32_t eq = r * b + m;
                for (uint32_t c = 0u; c < b; ++c) {
                    if (da[c][j] != 0u) {
                        const uint32_t col = c * b + m;
                        m_sq64[eq * sdim + col] = gf64_add(
                            m_sq64[eq * sdim + col],
                            gf64_scale_b(static_cast<uint16_t>(da[c][j]), gf64_one()));
                    }
                }
                const uint32_t col_z = m * b + r;
                m_sq64[eq * sdim + col_z] = gf64_add(
                    m_sq64[eq * sdim + col_z],
                    gf64_scale_b(static_cast<uint16_t>(db[m]), gf64_z()));
            }
        }
        if (!mat_inv_gf64(m_sq64, m_inv64, sdim)) {
            return LYNX_UNCORRECTABLE;
        }
        if (sdim <= 4u) {
            const uint32_t md = 4u * sdim;
            for (uint32_t r = 0u; r < sdim; ++r) {
                for (uint32_t c = 0u; c < sdim; ++c) {
                    uint16_t m16[16];
                    if (gf64_is_zero(m_inv64[r * sdim + c])) {
                        std::memset(m16, 0, sizeof(m16));
                    } else {
                        gf64_elem_to_mat16(m_inv64[r * sdim + c], m16);
                    }
                    for (uint32_t lr = 0u; lr < 4u; ++lr) {
                        for (uint32_t lc = 0u; lc < 4u; ++lc) {
                            minv_m16[(4u * r + lr) * md + (4u * c + lc)] = m16[lr * 4u + lc];
                        }
                    }
                }
            }
        }
        for (uint32_t m = 0u; m < b; ++m) {
            gf64_elem_to_mat16(gf64_inv(gf64_scale_b(static_cast<uint16_t>(db[m]), gf64_z())), z_db_inv_m16[m]);
        }
    } else {
        Gf256Elem* m_sq256 = start_gf256_array(mat_area, 64u * 64u);
        m_inv256           = start_gf256_array(mat_area + 64u * 64u * sizeof(Gf256Elem), 64u * 64u);
        mat32_sc           = start_u32_array(mat_area + 2u * 64u * 64u * sizeof(Gf256Elem), 4096u);
        for (uint32_t i = 0u; i < sdim * sdim; ++i) {
            m_sq256[i] = gf256_zero();
        }
        for (uint32_t r = 0u; r < b; ++r) {
            const uint32_t j = l4_mg[r];
            for (uint32_t m = 0u; m < b; ++m) {
                const uint32_t eq = r * b + m;
                for (uint32_t c = 0u; c < b; ++c) {
                    if (da[c][j] != 0u) {
                        const uint32_t col = c * b + m;
                        m_sq256[eq * sdim + col] = gf256_add(
                            m_sq256[eq * sdim + col],
                            gf256_scale_b(da[c][j], gf256_one()));
                    }
                }
                const uint32_t col_z = m * b + r;
                m_sq256[eq * sdim + col_z] = gf256_add(
                    m_sq256[eq * sdim + col_z],
                    gf256_scale_b(db[m], gf256_z()));
            }
        }
        if (!mat_inv_gf256(m_sq256, m_inv256, sdim)) {
            return LYNX_UNCORRECTABLE;
        }
        if (sdim <= 4u) {
            const uint32_t md = 8u * sdim;
            for (uint32_t r = 0u; r < sdim; ++r) {
                for (uint32_t c = 0u; c < sdim; ++c) {
                    uint32_t m32[64];
                    if (gf256_is_zero(m_inv256[r * sdim + c])) {
                        std::memset(m32, 0, sizeof(m32));
                    } else {
                        gf256_elem_to_mat32(m_inv256[r * sdim + c], m32);
                    }
                    for (uint32_t lr = 0u; lr < 8u; ++lr) {
                        for (uint32_t lc = 0u; lc < 8u; ++lc) {
                            mat32_sc[(8u * r + lr) * md + (8u * c + lc)] = m32[lr * 8u + lc];
                        }
                    }
                }
            }
        }
        for (uint32_t m = 0u; m < b; ++m) {
            gf256_elem_to_mat32(gf256_inv(gf256_scale_b(db[m], gf256_z())), z_db_inv_m32[m]);
        }
    }

    for (std::size_t off = 0u; off < pkt_b; off += strip_b) {
        const std::size_t rem = pkt_b - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        /* 1. Compute loc_ab[m][0..h-1] exclusively from surviving members of the b affected groups! */
        for (uint32_t m = 0u; m < b; ++m) {
            const uint32_t g   = l4_mg[m];
            const uint32_t spv = l4_piv[m];
            const uint32_t suk = l4_unk[m];
            for (uint32_t p = 0u; p < h; ++p) {
                const uint8_t* lsrcs[9];
                std::size_t lcnt = 0u;
                for (uint32_t s = 0u; s < n_g; ++s) {
                    if (s == spv || s == suk) {
                        continue;
                    }
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    lsrcs[lcnt++] = helper_packets[ext_nd * h + p] + off;
                }
                kt.xor_multi_region(loc_ab + static_cast<std::size_t>(m * h + p) * s_stride,
                                    lsrcs, lcnt, len, false);
            }
        }

        /* 2. For each m = 0..b-1 (packet t = l4_mg[m]): evaluate rv[m][0..h-1] strictly from masked packets! */
        uint8_t* q_ptrs[8];
        for (uint32_t j = 0u; j < h; ++j) {
            q_ptrs[j] = q_tmp + static_cast<std::size_t>(j) * s_stride;
        }
        for (uint32_t m = 0u; m < b; ++m) {
            const uint32_t t   = l4_mg[m];
            const uint32_t spv = l4_piv[m];
            const uint32_t suk = l4_unk[m];
            uint8_t* rv_m[8];
            for (uint32_t j = 0u; j < h; ++j) {
                rv_m[j] = rv_base + static_cast<std::size_t>(m * h + j) * s_stride;
            }

            if (plan->base_field_bits == 16u) {
                /* Compute sub_z_m[0..3] for group t across packets j = 0..3 */
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8_t* sz_in[10];
                    uint8_t sz_m8[2 * 10];
                    uint32_t sz_cnt = 0u;
                    for (uint32_t s = 1u; s < n_g; ++s) {
                        if (s == suk) {
                            continue;
                        }
                        const uint16_t cb = static_cast<uint16_t>(plan->tr_raw_b[t][s]);
                        if (cb == 0u) {
                            continue;
                        }
                        sz_in[sz_cnt] = (s == spv)
                            ? (loc_ab + static_cast<std::size_t>(m * 4u + j) * s_stride)
                            : (helper_packets[group_slot_to_ext(plan, t, s) * 4u + j] + off);
                        sz_m8[0u * 10u + sz_cnt] = static_cast<uint8_t>(cb & 0xFFu);
                        sz_m8[1u * 10u + sz_cnt] = static_cast<uint8_t>(cb >> 8u);
                        ++sz_cnt;
                    }
                    uint8_t* const sz_dst = sub_z_m + static_cast<std::size_t>(j) * s_stride;
                    if (sz_cnt == 0u) {
                        std::memset(sz_dst, 0, len);
                    } else {
                        std::memmove(&sz_m8[sz_cnt], &sz_m8[10u], sz_cnt);
                        uint8_t* sz_out2[2] = {sz_dst, tmp_a};
                        kt.gf8_matvec(sz_m8, 2u, sz_cnt, sz_in, sz_out2, len, false);
                        kt.gf16_muladd(sz_dst, tmp_a, 0x0100u, len);
                    }
                }

                const uint8_t* grp_ptrs[4][9] = {};
                for (uint32_t og = 0u; og < 4u; ++og) {
                    const uint8_t cm = grp_to_m[og];
                    for (uint32_t s = 1u; s < n_g; ++s) {
                        if (cm != 255u) {
                            if (s == l4_unk[cm]) {
                                continue;
                            }
                            if (s == l4_piv[cm]) {
                                grp_ptrs[og][s - 1u] = loc_ab + static_cast<std::size_t>(cm * 4u + t) * s_stride;
                                continue;
                            }
                        }
                        const uint32_t ext_nd = group_slot_to_ext(plan, og, s);
                        grp_ptrs[og][s - 1u] = helper_packets[ext_nd * 4u + t] + off;
                    }
                }
                uint8_t* out_l4_null[4] = {nullptr, nullptr, nullptr, nullptr};
                uint8_t* eo4[4] = {tmp_a, tmp_b, tmp_c, tmp_d};
                moore32_group_eval_strip(kt, is_all_sym, grp_ptrs, rv_m, out_l4_null, q_ptrs, eo4, nullptr, len);
                if (!is_all_sym) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t ext_g = plan->k + plan->l + j;
                        kt.xor_acc(rv_m[j], helper_packets[ext_g * 4u + t] + off, len);
                    }
                }
                kt.gf8_mul(rv_m[1], rv_m[1], 0x12u, len);
                kt.gf16_mul(rv_m[2], rv_m[2], 0x0100u, len);
                kt.gf16_mul(rv_m[3], rv_m[3], 0x1200u, len);
            } else {
                uint8_t* tmp3[3] = {tmp_a, tmp_b, tmp_c};
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t* slot_ptrs[9] = {};
                    for (uint32_t s = 1u; s < n_g; ++s) {
                        if (s == suk) {
                            continue;
                        }
                        if (s == spv) {
                            slot_ptrs[s - 1u] = loc_ab + static_cast<std::size_t>(m * 8u + j) * s_stride;
                        } else {
                            const uint32_t ext_nd = group_slot_to_ext(plan, t, s);
                            slot_ptrs[s - 1u] = helper_packets[ext_nd * 8u + j] + off;
                        }
                    }
                    fast_gf32_tr_rawb_strip(kt, is_all_sym, true, slot_ptrs,
                                            sub_z_m + static_cast<std::size_t>(j) * s_stride, tmp3, len);
                }

                Moore64Term terms[72];
                std::size_t n_terms = 0u;
                for (uint32_t og = 0u; og < 8u; ++og) {
                    const uint8_t cm = grp_to_m[og];
                    for (uint32_t s = 1u; s < n_g; ++s) {
                        const uint8_t* ptr = nullptr;
                        if (cm != 255u) {
                            if (s == l4_unk[cm]) {
                                continue;
                            }
                            if (s == l4_piv[cm]) {
                                ptr = loc_ab + static_cast<std::size_t>(cm * 8u + t) * s_stride;
                            }
                        }
                        if (ptr == nullptr) {
                            const uint32_t ext_nd = group_slot_to_ext(plan, og, s);
                            ptr = helper_packets[ext_nd * 8u + t] + off;
                        }
                        terms[n_terms++] = {ptr, static_cast<uint8_t>(og), static_cast<uint8_t>(s - 1u)};
                    }
                }
                uint8_t* tmp2[2] = {tmp_a, tmp_b};
                moore64_eval_all8_strip(kt, is_all_sym, true, terms, n_terms, rv_m, q_ptrs, tmp2, len);
                if (!is_all_sym) {
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t ext_g = plan->k + plan->l + j;
                        kt.xor_acc(rv_m[j], helper_packets[ext_g * 8u + t] + off, len);
                    }
                }
                for (uint32_t j = 1u; j < 8u; ++j) {
                    moore_scale_kb8_split(kt, rv_m[j], rv_m[j], j, len, true, false, tmp_a);
                }
            }

            for (uint32_t j = 0u; j < h; ++j) {
                bulk_tr_mul_z_add(plan, kt, rv_m[j], sub_z_m + static_cast<std::size_t>(j) * s_stride,
                                  1u, len, tmp_a, tmp_b, tmp_c);
            }
        }

        /* 3. Solve b^2 coupled packets U_c[l4_mg[p]] + local XOR pivots */
        const uint8_t* in_c[64];
        uint8_t*       out_c[64];
        for (uint32_t r = 0u; r < b; ++r) {
            const uint32_t j = l4_mg[r];
            for (uint32_t m = 0u; m < b; ++m) {
                in_c[r * b + m] = rv_base + static_cast<std::size_t>(m * h + j) * s_stride;
            }
        }
        for (uint32_t c = 0u; c < b; ++c) {
            for (uint32_t p = 0u; p < b; ++p) {
                out_c[c * b + p] = out_recovered[unk_oi[c]] + static_cast<std::size_t>(l4_mg[p]) * pkt_b + off;
            }
        }
        if (plan->base_field_bits == 16u) {
            if (sdim <= 4u && len <= 4096u) {
                const uint32_t md = 4u * sdim;
                const std::size_t lb = len / 4u;
                const uint8_t* sp_in[16];
                uint8_t* sp_out[16];
                for (uint32_t i = 0u; i < sdim; ++i) {
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        sp_in[4u * i + l]  = in_c[i] + l * lb;
                        sp_out[4u * i + l] = out_c[i] + l * lb;
                    }
                }
                kt.gf16_matvec(minv_m16, md, md, sp_in, sp_out, lb, false);
            } else {
                bulk_gf64_matvec_elems(kt, m_inv64, sdim, sdim, in_c, out_c, len, false);
            }
        } else {
            if (sdim <= 4u) {
                const uint32_t md    = 8u * sdim;
                const std::size_t lb = len / 8u;
                const std::size_t pb = lb / 2u;
                const uint8_t* sp_in[32];
                uint8_t* sp_out[32];
                for (uint32_t i = 0u; i < sdim; ++i) {
                    for (uint32_t l = 0u; l < 8u; ++l) {
                        sp_in[8u * i + l]  = in_c[i] + l * lb;
                        sp_out[8u * i + l] = out_c[i] + l * lb;
                    }
                }
                kt.gf32_split_matvec(mat32_sc, md, md, sp_in, sp_out, pb, 1u, false);
            } else {
                bulk_gf256_matvec_elems(kt, m_inv256, sdim, sdim, in_c, out_c, len, false, mat32_sc);
            }
        }
        for (uint32_t c = 0u; c < b; ++c) {
            for (uint32_t p = 0u; p < b; ++p) {
                const uint32_t gp = l4_mg[p];
                kt.xor_diff(loc_ab + static_cast<std::size_t>(c * h + gp) * s_stride,
                            out_c[c * b + p],
                            out_recovered[piv_oi[c]] + static_cast<std::size_t>(gp) * pkt_b + off,
                            len);
            }
        }

        /* 4. Closed-form z^{-1} back-substitution for all remaining packets j notin l4_mg! */
        for (uint32_t j = 0u; j < h; ++j) {
            if (in_mg[j]) {
                continue;
            }
            for (uint32_t m = 0u; m < b; ++m) {
                uint8_t* const r_mj = rv_base + static_cast<std::size_t>(m * h + j) * s_stride;
                for (uint32_t c = 0u; c < b; ++c) {
                    if (da[c][j] == 0u) {
                        continue;
                    }
                    const uint8_t* u_cm = out_c[c * b + m]; /* U_c[l4_mg[m]] */
                    if (plan->base_field_bits == 16u) {
                        bulk_gf64_scale_b_add(kt, r_mj, u_cm, static_cast<uint16_t>(da[c][j]), len);
                    } else {
                        bulk_gf256_scale_b_add(kt, r_mj, u_cm, da[c][j], len, tmp_a, tmp_b);
                    }
                }
                uint8_t* const u_mj = out_recovered[unk_oi[m]] + static_cast<std::size_t>(j) * pkt_b + off;
                uint8_t* const p_mj = out_recovered[piv_oi[m]] + static_cast<std::size_t>(j) * pkt_b + off;
                if (plan->base_field_bits == 16u) {
                    bulk_gf64_mul_mat16(kt, u_mj, r_mj, z_db_inv_m16[m], len, false);
                } else {
                    bulk_gf256_mul_mat32(kt, u_mj, r_mj, z_db_inv_m32[m], len, false);
                }
                kt.xor_diff(loc_ab + static_cast<std::size_t>(m * h + j) * s_stride, u_mj, p_mj, len);
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult repair_transpose_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    const uint32_t h         = plan->r;
    const uint32_t n_g       = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const std::size_t pkt_b  = shard_bytes / h;
    const std::size_t stride = round_up_64(pkt_b);

    /* Validate all required helper packets are non-null BEFORE mutating any output */
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        for (uint32_t ps = 0u; ps < h; ++ps) {
            if (rp.helper_mask[nd * h + ps] != 0u && helper_packets[nd * h + ps] == nullptr) {
                return LYNX_NEED_MORE_DATA;
            }
        }
    }

    uint32_t tg = 0u, sa = 0u, sb = 0u;
    const uint32_t mode = classify_transpose_repair(plan, rp.erased_nodes, rp.erased_count, &tg, &sa, &sb);
    if (mode == 0u) {
        return LYNX_UNCORRECTABLE;
    }

    if (mode == 1u) {
        if (rp.erased_count == 1u && node_group_of(plan, rp.erased_nodes[0]) == h) {
            const uint8_t* avail_1[80][8] = {};
            for (uint32_t d = 0u; d < plan->k; ++d) {
                for (uint32_t t = 0u; t < h; ++t) {
                    avail_1[d][t] = helper_packets[d * h + t];
                }
            }
            uint8_t* out_glob[8] = {};
            const uint32_t j_idx = rp.erased_nodes[0] - (plan->k + plan->l);
            out_glob[j_idx] = out_recovered[0];
            repair_transpose_erased_globals_pkts(plan, kt, avail_1, out_glob, pkt_b, ws);
            return LYNX_SUCCESS;
        }
        for (uint32_t i = 0u; i < rp.erased_count; ++i) {
            const uint32_t nd = rp.erased_nodes[i];
            const uint32_t g  = node_group_of(plan, nd);
            for (uint32_t p = 0u; p < h; ++p) {
                const uint8_t* lsrcs[9];
                std::size_t lcnt = 0u;
                for (uint32_t s = 0u; s < n_g; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    if (ext_nd != nd) {
                        lsrcs[lcnt++] = helper_packets[ext_nd * h + p];
                    }
                }
                kt.xor_multi_region(out_recovered[i] + static_cast<std::size_t>(p) * pkt_b, lsrcs, lcnt, pkt_b, false);
            }
        }
        return LYNX_SUCCESS;
    }

    if (mode == 2u) {
        return repair_transpose_mode2(plan, kt, rp, helper_packets, out_recovered, pkt_b, tg, sa, sb, ws);
    }
    {
        uint32_t l4_mg[8], l4_piv[8], l4_unk[8], l4_b = 0u;
        if (classify_l4_double_loss(plan, rp.erased_nodes, rp.erased_count, l4_mg, l4_piv, l4_unk, &l4_b)) {
            return repair_transpose_l4_double_loss(
                plan, kt, rp, helper_packets, out_recovered, pkt_b, l4_mg, l4_piv, l4_unk, l4_b, ws, ws_bytes);
        }
    }

    /* Mode 3: General multi-loss transpose solver (peel singletons, then Schur-complement or batched fallback). */
    bool is_erased[80];
    uint32_t out_idx_of[80];
    std::memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < 80u; ++i) {
        out_idx_of[i] = 255u;
    }
    for (uint32_t i = 0u; i < rp.erased_count; ++i) {
        is_erased[rp.erased_nodes[i]]  = true;
        out_idx_of[rp.erased_nodes[i]] = i;
    }

    const uint8_t* avail_pkt[80][8];
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        for (uint32_t p = 0u; p < h; ++p) {
            avail_pkt[nd][p] = is_erased[nd] ? nullptr : helper_packets[nd * h + p];
        }
    }

    /* 1. Peel any singleton-loss groups directly into out_recovered via xor_multi_region */
    uint32_t grp_loss_cnt[8];
    uint32_t grp_loss_slots[8][10];
    std::memset(grp_loss_cnt, 0, sizeof(grp_loss_cnt));
    for (uint32_t g = 0u; g < h; ++g) {
        for (uint32_t s = 0u; s < n_g; ++s) {
            const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
            if (is_erased[ext_nd]) {
                grp_loss_slots[g][grp_loss_cnt[g]++] = s;
            }
        }
        if (grp_loss_cnt[g] == 1u) {
            const uint32_t lost_s   = grp_loss_slots[g][0];
            const uint32_t lost_ext = group_slot_to_ext(plan, g, lost_s);
            const uint32_t oi       = out_idx_of[lost_ext];
            for (uint32_t p = 0u; p < h; ++p) {
                uint8_t* dst_p = out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b;
                const uint8_t* lsrcs[9];
                std::size_t lcnt = 0u;
                for (uint32_t s = 0u; s < n_g; ++s) {
                    if (s != lost_s) {
                        lsrcs[lcnt++] = avail_pkt[group_slot_to_ext(plan, g, s)][p];
                    }
                }
                kt.xor_multi_region(dst_p, lsrcs, lcnt, pkt_b, false);
                avail_pkt[lost_ext][p] = dst_p;
            }
            is_erased[lost_ext] = false;
            grp_loss_cnt[g]     = 0u;
        }
    }

    TrUnkNode unk_nodes[8];
    uint32_t num_unk_nodes = 0u;
    uint32_t grp_piv_slot[8];
    uint32_t multi_grps[8];
    uint8_t  grp_to_mg[8];
    uint32_t mg_cnt = 0u;
    for (uint32_t g = 0u; g < h; ++g) {
        grp_piv_slot[g] = 255u;
        grp_to_mg[g]    = 255u;
        if (grp_loss_cnt[g] >= 2u) {
            grp_piv_slot[g]      = grp_loss_slots[g][0];
            grp_to_mg[g]         = static_cast<uint8_t>(mg_cnt);
            multi_grps[mg_cnt++] = g;
            for (uint32_t i = 1u; i < grp_loss_cnt[g]; ++i) {
                const uint32_t s = grp_loss_slots[g][i];
                unk_nodes[num_unk_nodes++] = {false, g, s, grp_piv_slot[g], group_slot_to_ext(plan, g, s)};
            }
        }
    }
    uint32_t erased_glob_cnt = 0u;
    if (plan->is_all_symbol == 0u) {
        for (uint32_t j = 0u; j < h; ++j) {
            const uint32_t ext_g = plan->k + plan->l + j;
            if (is_erased[ext_g]) {
                unk_nodes[num_unk_nodes++] = {true, h, j, 0u, ext_g};
                ++erased_glob_cnt;
            }
        }
    }
    if (num_unk_nodes == 0u) {
        return LYNX_SUCCESS;
    }

    const uint32_t u_data = num_unk_nodes - erased_glob_cnt;
    if (u_data == 0u && erased_glob_cnt > 0u) {
        uint8_t* out_glob[8] = {};
        for (uint32_t j = 0u; j < h; ++j) {
            const uint32_t ext_g = plan->k + plan->l + j;
            if (is_erased[ext_g]) {
                out_glob[j] = out_recovered[out_idx_of[ext_g]];
            }
        }
        repair_transpose_erased_globals_pkts(plan, kt, avail_pkt, out_glob, pkt_b, ws);
        return LYNX_SUCCESS;
    }
    if (mg_cnt >= 1u && mg_cnt <= 4u && u_data <= (h - erased_glob_cnt)) {
        if (repair_transpose_mode3_schur(
                plan, kt, is_erased, out_idx_of, avail_pkt,
                grp_piv_slot, multi_grps, grp_to_mg, mg_cnt, unk_nodes, u_data,
                out_recovered, pkt_b, stride, ws, ws_bytes)) {
            if (erased_glob_cnt > 0u) {
                for (uint32_t nd = 0u; nd < plan->k; ++nd) {
                    if (is_erased[nd]) {
                        const uint32_t oi = out_idx_of[nd];
                        for (uint32_t p = 0u; p < h; ++p) {
                            avail_pkt[nd][p] = out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b;
                        }
                    }
                }
                uint8_t* out_glob[8] = {};
                for (uint32_t j = 0u; j < h; ++j) {
                    const uint32_t ext_g = plan->k + plan->l + j;
                    if (is_erased[ext_g]) {
                        out_glob[j] = out_recovered[out_idx_of[ext_g]];
                    }
                }
                repair_transpose_erased_globals_pkts(plan, kt, avail_pkt, out_glob, pkt_b, ws);
            }
            return LYNX_SUCCESS;
        }
    }

    return repair_transpose_mode3_fallback(
        plan, kt, is_erased, out_idx_of, avail_pkt, grp_loss_cnt, grp_loss_slots,
        grp_piv_slot, unk_nodes, num_unk_nodes, out_recovered, pkt_b, stride, ws);
}

/* ========================================================================== */
/* FROB16 (alpha = 1) Encode, Verify, Repair & Direct On-Demand Solve         */
/* ========================================================================== */

LynxResult plan_repair_frob16(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept {
    if (erased_nodes == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_count > 40u) {
        return LYNX_UNCORRECTABLE;
    }
    bool is_erased[40];
    std::memset(is_erased, 0, sizeof(is_erased));
    uint32_t grp_loss[4] = {0u, 0u, 0u, 0u};
    uint32_t glob_loss   = 0u;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= 40u || is_erased[nd]) {
            return LYNX_INVALID_ARGUMENT;
        }
        is_erased[nd] = true;
        const uint32_t g = node_group_of(plan, nd);
        if (g < 4u) {
            ++grp_loss[g];
        } else {
            ++glob_loss;
        }
    }
    if (erased_count > 8u) {
        return LYNX_UNCORRECTABLE;
    }
    uint32_t excess = glob_loss;
    for (uint32_t g = 0u; g < 4u; ++g) {
        if (grp_loss[g] >= 2u) {
            excess += (grp_loss[g] - 1u);
        }
    }
    if (excess > 4u) {
        return LYNX_UNCORRECTABLE;
    }

    std::memset(out_rp, 0, sizeof(*out_rp));
    out_rp->erased_count = erased_count;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        out_rp->erased_nodes[i] = erased_nodes[i];
    }

    if (excess == 0u) {
        /* Pure local XOR peeling for all singleton-loss groups */
        for (uint32_t g = 0u; g < 4u; ++g) {
            if (grp_loss[g] == 1u) {
                for (uint32_t s = 0u; s < 9u; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    if (!is_erased[ext_nd]) {
                        out_rp->helper_mask[ext_nd] = 1u;
                    }
                }
            }
        }
        out_rp->is_fast_schedule = 1u;
    } else if (excess == glob_loss) {
        /* L1: Pure global (+ optional singleton-local) repair: read 32 data/singleton-peel shards,
         * omitting all surviving global parities (35S -> 32S, worst cut 0.914x -> 1.000x, mean 3.08x!). */
        for (uint32_t nd = 0u; nd < 32u; ++nd) {
            if (!is_erased[nd]) {
                out_rp->helper_mask[nd] = 1u;
            }
        }
        for (uint32_t g = 0u; g < 4u; ++g) {
            if (grp_loss[g] == 1u && !is_erased[32u + g]) {
                out_rp->helper_mask[32u + g] = 1u;
            }
        }
        out_rp->is_fast_schedule = 1u;
    } else {
        /* General MR recovery: read all surviving data nodes, all surviving locals of lossy groups,
         * and all surviving globals */
        for (uint32_t nd = 0u; nd < 40u; ++nd) {
            if (is_erased[nd]) {
                continue;
            }
            if (nd >= 32u && nd < 36u && grp_loss[nd - 32u] == 0u) {
                continue;
            }
            out_rp->helper_mask[nd] = 1u;
        }
        out_rp->is_fast_schedule = 0u;
    }

    for (uint32_t nd = 0u; nd < 40u; ++nd) {
        if (out_rp->helper_mask[nd] != 0u) {
            ++out_rp->helper_nodes;
            ++out_rp->packets_read;
            ++out_rp->total_extents;
            out_rp->max_helper_extents = 1u;
            const uint32_t g = node_group_of(plan, nd);
            if (g >= 4u || grp_loss[g] == 0u) {
                ++out_rp->remote_packets_read;
            }
        }
    }
    out_rp->equal_packed_feasible = 1u;
    return LYNX_SUCCESS;
}

LynxResult solve_frob16_core(
    const LrcPlan*          plan,
    const Frob16OrbitTable* table, /* nullptr => direct on-demand 4x4 Gauss-Jordan */
    const KernelTable&      kt,
    const LrcRepairPlan&    rp,
    const uint8_t* const*   helper_packets,
    uint8_t* const*         out_recovered,
    std::size_t             shard_bytes,
    uint8_t*                ws) noexcept {
    /* Validate required helpers before mutating outputs */
    for (uint32_t nd = 0u; nd < 40u; ++nd) {
        if (rp.helper_mask[nd] != 0u && helper_packets[nd] == nullptr) {
            return LYNX_NEED_MORE_DATA;
        }
    }

    bool is_erased[40];
    uint32_t out_idx_of[40];
    std::memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t nd = 0u; nd < 40u; ++nd) {
        out_idx_of[nd] = 255u;
    }
    for (uint32_t i = 0u; i < rp.erased_count; ++i) {
        is_erased[rp.erased_nodes[i]]  = true;
        out_idx_of[rp.erased_nodes[i]] = i;
    }

    const uint8_t* avail[40];
    for (uint32_t nd = 0u; nd < 40u; ++nd) {
        avail[nd] = is_erased[nd] ? nullptr : helper_packets[nd];
    }

    /* 1. Peel singleton-loss groups via fused xor_multi_region (0 RMW!). */
    uint32_t grp_loss_cnt[4] = {0u, 0u, 0u, 0u};
    uint32_t grp_loss_slots[4][9];
    for (uint32_t g = 0u; g < 4u; ++g) {
        for (uint32_t s = 0u; s < 9u; ++s) {
            const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
            if (is_erased[ext_nd]) {
                grp_loss_slots[g][grp_loss_cnt[g]++] = s;
            }
        }
        if (grp_loss_cnt[g] == 1u) {
            const uint32_t lost_s   = grp_loss_slots[g][0];
            const uint32_t lost_ext = group_slot_to_ext(plan, g, lost_s);
            uint8_t* dst            = out_recovered[out_idx_of[lost_ext]];
            const uint8_t* srcs[8];
            std::size_t scnt = 0u;
            for (uint32_t s = 0u; s < 9u; ++s) {
                if (s != lost_s) {
                    srcs[scnt++] = avail[group_slot_to_ext(plan, g, s)];
                }
            }
            kt.xor_multi_region(dst, srcs, scnt, shard_bytes, false);
            avail[lost_ext]     = dst;
            is_erased[lost_ext] = false;
            grp_loss_cnt[g]     = 0u;
        }
    }

    /* 2. Build reduced cost-u (u <= 4) system */
    uint32_t num_unk = 0u;
    uint32_t unk_ext[4];
    bool     unk_is_glob[4];
    uint32_t unk_g[4];
    uint32_t unk_slot[4];
    uint64_t mask40 = 0u;

    for (uint32_t g = 0u; g < 4u; ++g) {
        if (grp_loss_cnt[g] >= 2u) {
            const uint32_t piv = grp_loss_slots[g][0];
            mask40 |= (uint64_t(1u) << (9u * g + piv));
            for (uint32_t i = 1u; i < grp_loss_cnt[g]; ++i) {
                const uint32_t s = grp_loss_slots[g][i];
                mask40 |= (uint64_t(1u) << (9u * g + s));
                unk_ext[num_unk]     = group_slot_to_ext(plan, g, s);
                unk_is_glob[num_unk] = false;
                unk_g[num_unk]       = g;
                unk_slot[num_unk]    = s;
                ++num_unk;
            }
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (is_erased[36u + j]) {
            mask40 |= (uint64_t(1u) << (36u + j));
            unk_ext[num_unk]     = 36u + j;
            unk_is_glob[num_unk] = true;
            unk_g[num_unk]       = 4u;
            unk_slot[num_unk]    = j;
            ++num_unk;
        }
    }
    if (num_unk == 0u) {
        return LYNX_SUCCESS;
    }

    /* L1 fast path: when all remaining unknowns are global parities (avail[0..31] 100% populated!),
     * evaluate directly via 16 KiB-strip kt.gf16_matvec (bypassing 4x4 row_inv & orbit lookup!). */
    bool all_unk_glob = true;
    for (uint32_t u = 0u; u < num_unk; ++u) {
        if (!unk_is_glob[u]) {
            all_unk_glob = false;
            break;
        }
    }
    if (all_unk_glob) {
        uint16_t m_glob[4 * 32];
        for (uint32_t u = 0u; u < num_unk; ++u) {
            std::memcpy(&m_glob[u * 32u], plan->c16[unk_slot[u]], 32u * sizeof(uint16_t));
        }
        const std::size_t strip_b = 16384u;
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
            const std::size_t rem = shard_bytes - off;
            const std::size_t len = (rem < strip_b) ? rem : strip_b;
            const uint8_t* in32[32];
            for (uint32_t d = 0u; d < 32u; ++d) {
                in32[d] = avail[d] + off;
            }
            uint8_t* out_u[4];
            for (uint32_t u = 0u; u < num_unk; ++u) {
                out_u[u] = out_recovered[out_idx_of[unk_ext[u]]] + off;
            }
            kt.gf16_matvec(m_glob, num_unk, 32u, in32, out_u, len, false);
        }
        return LYNX_SUCCESS;
    }

    /* 3. Obtain 4x4 row-chord inverse FIRST (before touching payload!) */
    uint16_t row_inv[4][4];
    uint32_t unk_row_in_padded[4];

    uint64_t padded_mask = mask40;
    uint32_t padded_cnt  = num_unk;
    for (uint32_t j = 0u; j < 4u && padded_cnt < 4u; ++j) {
        if (((padded_mask >> (36u + j)) & 1u) == 0u) {
            padded_mask |= (uint64_t(1u) << (36u + j));
            ++padded_cnt;
        }
    }

    {
        uint32_t row_idx = 0u;
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint16_t gm = static_cast<uint16_t>((padded_mask >> (9u * g)) & 0x1FFu);
            if (gm == 0u) {
                continue;
            }
            bool saw_piv = false;
            for (uint32_t s = 0u; s < 9u; ++s) {
                if (((gm >> s) & 1u) != 0u) {
                    if (!saw_piv) {
                        saw_piv = true;
                    } else {
                        for (uint32_t u = 0u; u < num_unk; ++u) {
                            if (!unk_is_glob[u] && unk_g[u] == g && unk_slot[u] == s) {
                                unk_row_in_padded[u] = row_idx;
                            }
                        }
                        ++row_idx;
                    }
                }
            }
        }
        const uint16_t gg = static_cast<uint16_t>((padded_mask >> 36u) & 0xFu);
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (((gg >> j) & 1u) != 0u) {
                for (uint32_t u = 0u; u < num_unk; ++u) {
                    if (unk_is_glob[u] && unk_slot[u] == j) {
                        unk_row_in_padded[u] = row_idx;
                    }
                }
                ++row_idx;
            }
        }
    }

    uint16_t solve_mat[4][4];
    std::memset(solve_mat, 0, sizeof(solve_mat));
    if (table != nullptr) {
        const LynxResult lr = frob16_orbit_lookup_inverse(table, padded_mask, row_inv, nullptr, nullptr);
        if (lr != LYNX_SUCCESS) {
            return lr;
        }
        for (uint32_t u = 0u; u < num_unk; ++u) {
            const uint32_t col_in_inv = unk_row_in_padded[u];
            for (uint32_t k = 0u; k < 4u; ++k) {
                solve_mat[u][k] = row_inv[k][col_in_inv];
            }
        }
    } else {
        /* TB-2 / OPT-LX-R2-9: Schur-identity inverse pruning (4x4 -> 1x1 gf16_inv, 2x2 Cramer, or 3x3). */
        const uint16_t pad_bits = static_cast<uint16_t>(((padded_mask ^ mask40) >> 36u) & 0xFu);
        const uint16_t orig_gg  = static_cast<uint16_t>((mask40 >> 36u) & 0xFu);
        uint32_t act_cols[4];
        uint32_t n_act = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (((pad_bits >> j) & 1u) == 0u) {
                act_cols[n_act++] = j;
            }
        }
        uint16_t sub_m[16];
        uint16_t sub_inv[16];
        std::memset(sub_m, 0, sizeof(sub_m));
        uint32_t act_rows[4];
        uint32_t r_cnt = 0u;
        uint32_t full_row = 0u;
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint16_t gm = static_cast<uint16_t>((padded_mask >> (9u * g)) & 0x1FFu);
            if (gm == 0u) {
                continue;
            }
            uint32_t piv = 9u;
            for (uint32_t s = 0u; s < 9u; ++s) {
                if (((gm >> s) & 1u) != 0u) {
                    if (piv == 9u) {
                        piv = s;
                    } else {
                        for (uint32_t c = 0u; c < n_act; ++c) {
                            const uint32_t j = act_cols[c];
                            const uint16_t cs = (s == 0u) ? 0u : plan->c16[j][8u * g + (s - 1u)];
                            const uint16_t cp = (piv == 0u) ? 0u : plan->c16[j][8u * g + (piv - 1u)];
                            sub_m[r_cnt * n_act + c] = static_cast<uint16_t>(cs ^ cp);
                        }
                        act_rows[r_cnt++] = full_row++;
                    }
                }
            }
        }
        const uint16_t gg = static_cast<uint16_t>((padded_mask >> 36u) & 0xFu);
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (((gg >> j) & 1u) != 0u) {
                if (((orig_gg >> j) & 1u) != 0u) {
                    for (uint32_t c = 0u; c < n_act; ++c) {
                        sub_m[r_cnt * n_act + c] = (act_cols[c] == j) ? 1u : 0u;
                    }
                    act_rows[r_cnt++] = full_row;
                }
                ++full_row;
            }
        }
        if (n_act == 1u) {
            if (sub_m[0] == 0u) {
                return LYNX_UNCORRECTABLE;
            }
            sub_inv[0] = gf16_inv_s(sub_m[0]);
        } else if (n_act == 2u) {
            const uint16_t det = static_cast<uint16_t>(
                gf16_mul_s(sub_m[0], sub_m[3]) ^ gf16_mul_s(sub_m[1], sub_m[2]));
            if (det == 0u) {
                return LYNX_UNCORRECTABLE;
            }
            const uint16_t idet = gf16_inv_s(det);
            sub_inv[0] = gf16_mul_s(sub_m[3], idet);
            sub_inv[1] = gf16_mul_s(sub_m[1], idet);
            sub_inv[2] = gf16_mul_s(sub_m[2], idet);
            sub_inv[3] = gf16_mul_s(sub_m[0], idet);
        } else {
            if (!mat_inv_gf16(sub_m, sub_inv, n_act)) {
                return LYNX_UNCORRECTABLE;
            }
        }
        for (uint32_t u = 0u; u < num_unk; ++u) {
            const uint32_t target_full = unk_row_in_padded[u];
            uint32_t r_sub = 0u;
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                if (act_rows[r] == target_full) {
                    r_sub = r;
                    break;
                }
            }
            for (uint32_t c = 0u; c < n_act; ++c) {
                solve_mat[u][act_cols[c]] = sub_inv[c * n_act + r_sub];
            }
        }
    }

    struct FrobSrc {
        uint8_t idx;     /* ext node (0..39) or group g (0..3) */
        uint8_t is_lsum;
    };
    FrobSrc f_srcs[40];
    uint16_t m_fused[4 * 40];
    uint32_t n_fsrc = 0u;

    for (uint32_t d = 0u; d < 32u; ++d) {
        if (is_erased[d]) {
            continue;
        }
        uint16_t cv[4];
        uint16_t any = 0u;
        for (uint32_t u = 0u; u < num_unk; ++u) {
            uint16_t acc = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint16_t sm = solve_mat[u][k];
                if (sm != 0u) {
                    acc = static_cast<uint16_t>(acc ^ gf16_mul_s(sm, plan->c16[k][d]));
                }
            }
            cv[u] = acc;
            any = static_cast<uint16_t>(any | acc);
        }
        if (any != 0u) {
            f_srcs[n_fsrc] = {static_cast<uint8_t>(d), 0u};
            for (uint32_t u = 0u; u < num_unk; ++u) {
                m_fused[u * 40u + n_fsrc] = cv[u];
            }
            ++n_fsrc;
        }
    }
    for (uint32_t g = 0u; g < 4u; ++g) {
        if (grp_loss_cnt[g] >= 2u) {
            const uint32_t piv_s = grp_loss_slots[g][0];
            if (piv_s >= 1u) {
                const uint32_t piv_d = 8u * g + (piv_s - 1u);
                uint16_t cv[4];
                uint16_t any = 0u;
                for (uint32_t u = 0u; u < num_unk; ++u) {
                    uint16_t acc = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint16_t sm = solve_mat[u][k];
                        if (sm != 0u) {
                            acc = static_cast<uint16_t>(acc ^ gf16_mul_s(sm, plan->c16[k][piv_d]));
                        }
                    }
                    cv[u] = acc;
                    any = static_cast<uint16_t>(any | acc);
                }
                if (any != 0u) {
                    f_srcs[n_fsrc] = {static_cast<uint8_t>(g), 1u};
                    for (uint32_t u = 0u; u < num_unk; ++u) {
                        m_fused[u * 40u + n_fsrc] = cv[u];
                    }
                    ++n_fsrc;
                }
            }
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (!is_erased[36u + j]) {
            uint16_t any = 0u;
            for (uint32_t u = 0u; u < num_unk; ++u) {
                any = static_cast<uint16_t>(any | solve_mat[u][j]);
            }
            if (any != 0u) {
                f_srcs[n_fsrc] = {static_cast<uint8_t>(36u + j), 0u};
                for (uint32_t u = 0u; u < num_unk; ++u) {
                    m_fused[u * 40u + n_fsrc] = solve_mat[u][j];
                }
                ++n_fsrc;
            }
        }
    }
    for (uint32_t u = 1u; u < num_unk; ++u) {
        std::memmove(&m_fused[u * n_fsrc], &m_fused[u * 40u], static_cast<std::size_t>(n_fsrc) * sizeof(uint16_t));
    }

    uint8_t* solve_base[4];
    for (uint32_t u = 0u; u < num_unk; ++u) {
        solve_base[u] = out_recovered[out_idx_of[unk_ext[u]]];
        avail[unk_ext[u]] = solve_base[u];
    }

    /* 5. Fused L2-strip loop: on AVX512_GFNI at S > 8 KiB gf16_matvec beats muladd by ~1.3-1.47x;
     *    at S <= 8 KiB dst stays L1D-hot so linear muladd avoids 32-stream cold-DRAM LFB thrashing! */
    const bool single_gf16_stream = (num_unk == 1u &&
                                     (kt.isa != LYNX_ISA_AVX512_GFNI || shard_bytes <= 8192u));
    const std::size_t strip_b = single_gf16_stream ? 1048576u : 16384u;
    const std::size_t s_stride = round_up_64((shard_bytes < strip_b) ? shard_bytes : strip_b);
    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < 4u; ++g) {
            if (grp_loss_cnt[g] < 2u) {
                continue;
            }
            uint8_t* lp = ws + static_cast<std::size_t>(g) * s_stride;
            const uint8_t* lsrcs[8];
            std::size_t lcnt = 0u;
            for (uint32_t s = 0u; s < 9u; ++s) {
                const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                if (!is_erased[ext_nd]) {
                    lsrcs[lcnt++] = avail[ext_nd] + off;
                }
            }
            kt.xor_multi_region(lp, lsrcs, lcnt, len, false);
        }

        const uint8_t* in_s[40];
        for (uint32_t k = 0u; k < n_fsrc; ++k) {
            in_s[k] = (f_srcs[k].is_lsum == 0u)
                ? (avail[f_srcs[k].idx] + off)
                : (ws + static_cast<std::size_t>(f_srcs[k].idx) * s_stride);
        }
        uint8_t* out_s[4];
        for (uint32_t u = 0u; u < num_unk; ++u) {
            out_s[u] = solve_base[u] + off;
        }
        if (n_fsrc == 0u) {
            for (uint32_t u = 0u; u < num_unk; ++u) {
                std::memset(out_s[u], 0, len);
            }
        } else if (single_gf16_stream) {
            uint8_t* dst = out_s[0];
            if (m_fused[0] == 1u) {
                std::memcpy(dst, in_s[0], len);
            } else {
                kt.gf16_mul(dst, in_s[0], m_fused[0], len);
            }
            for (uint32_t k = 1u; k < n_fsrc; ++k) {
                const uint16_t cf = m_fused[k];
                if (cf == 1u) {
                    kt.xor_acc(dst, in_s[k], len);
                } else if (cf != 0u) {
                    kt.gf16_muladd(dst, in_s[k], cf, len);
                }
            }
        } else {
            kt.gf16_matvec(m_fused, num_unk, n_fsrc, in_s, out_s, len, false);
        }

        for (uint32_t g = 0u; g < 4u; ++g) {
            if (grp_loss_cnt[g] < 2u) {
                continue;
            }
            const uint32_t piv_ext = group_slot_to_ext(plan, g, grp_loss_slots[g][0]);
            uint8_t* dst = out_recovered[out_idx_of[piv_ext]] + off;
            const uint8_t* psrcs[8];
            psrcs[0] = ws + static_cast<std::size_t>(g) * s_stride;
            std::size_t pcnt = 1u;
            for (uint32_t i = 1u; i < grp_loss_cnt[g]; ++i) {
                const uint32_t nonpiv_ext = group_slot_to_ext(plan, g, grp_loss_slots[g][i]);
                psrcs[pcnt++] = avail[nonpiv_ext] + off;
            }
            kt.xor_multi_region(dst, psrcs, pcnt, len, false);
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

/* ========================================================================== */
/* Public / Internal Exported Challenger Functions                            */
/* ========================================================================== */

void build_frob16_chart(Frob16SeedKind seed_kind, uint16_t out_chart[4][9][4]) noexcept {
    static const uint16_t kU0[4] = {11u, 69u, 220u, 147u};
    if (seed_kind == FROB16_SEED_KUMMER_VK) {
        static const uint32_t kJ[9] = {0u, 210u, 19u, 47u, 238u, 144u, 248u, 113u, 9u};
        const uint16_t zeta = gf16_pow_s(489u, 255u);
        uint16_t v0[9];
        for (uint32_t s = 0u; s < 9u; ++s) {
            v0[s] = gf16_mul_s(10u, gf16_pow_s(zeta, kJ[s]));
        }
        make_cauchy_frob16(v0, kU0, out_chart);
        return;
    }
    if (seed_kind == FROB16_SEED_RATIONAL_V0) {
        static const uint16_t kV0[9] = {
            10u, 30883u, 15701u, 30939u, 15720u, 39326u, 39381u, 39175u, 39244u
        };
        make_cauchy_frob16(kV0, kU0, out_chart);
        return;
    }
    build_es01_chart(out_chart);
}


void encode_transpose_stripe_pkts_strided(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_pkt_ptrs,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           out_pkt_stride,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    encode_transpose_stripe_pkts(
        plan, kt, data_pkt_ptrs, local_parities, global_parities,
        shard_bytes, ws, ws_bytes, out_pkt_stride);
}

LynxResult verify_transpose_stripe_strided(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    std::size_t           in_pkt_stride,
    uint8_t*              ws) noexcept {
    return verify_transpose_stripe(plan, kt, all_shards, shard_bytes, ws, in_pkt_stride);
}

LynxResult init_challenger_plan(
    LrcArenaVariant variant,
    Frob16SeedKind  frob16_seed,
    LrcPlan*        plan) noexcept {
    switch (variant) {
        case LRC_VAR_ARENA_AS_PACK4_LW:
            init_as_pack4_plan(plan, false);
            precompute_as4_single_repairs(plan);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_AS_PACK4_RF:
            init_as_pack4_plan(plan, true);
            precompute_as4_single_repairs(plan);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_FROB16_ONDEMAND:
        case LRC_VAR_ARENA_FROB16_ORBIT_SORTED: {
            if (frob16_seed != FROB16_SEED_KUMMER_VK &&
                frob16_seed != FROB16_SEED_RATIONAL_V0 &&
                frob16_seed != FROB16_SEED_GENUS1_ES) {
                return LYNX_INVALID_ARGUMENT;
            }
            plan->k               = 32u;
            plan->l               = 4u;
            plan->r               = 4u;
            plan->n               = 40u;
            plan->alpha           = 1u;
            plan->symbol_bytes    = 2u;
            plan->base_field_bits = 16u;
            plan->distance        = 6u;
            plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                            LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;
            plan->same_offset     = 1u;
            plan->is_all_symbol   = 0u;
            plan->frob16_seed     = static_cast<uint32_t>(frob16_seed);
            plan->pkt_phys_order[0] = 0u;
            plan->pkt_to_phys[0]    = 0u;
            for (uint32_t g = 0u; g < 4u; ++g) {
                plan->group_sizes[g]  = 8u;
                plan->group_starts[g] = 8u * g;
            }
            uint16_t chart[4][9][4];
            build_frob16_chart(frob16_seed, chart);
            for (uint32_t g = 0u; g < 4u; ++g) {
                for (uint32_t s = 1u; s < 9u; ++s) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        plan->c16[j][8u * g + (s - 1u)] = chart[g][s][j];
                    }
                }
            }
            /* L8: Derive & validate Frobenius conjugate pairs (a+bz)x + (a+b+bz)y = (a+bz)(x^y) + b*y */
            bool used_d[32] = {};
            uint32_t npairs = 0u;
            for (uint32_t d0 = 0u; d0 < 32u; ++d0) {
                if (used_d[d0]) {
                    continue;
                }
                for (uint32_t d1 = d0 + 1u; d1 < 32u; ++d1) {
                    if (used_d[d1]) {
                        continue;
                    }
                    bool conj_ok = true;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint16_t cx = plan->c16[j][d0];
                        const uint16_t cy = plan->c16[j][d1];
                        const uint16_t b  = static_cast<uint16_t>((cx >> 8u) & 0xFFu);
                        if (static_cast<uint16_t>(cx ^ cy) != b) {
                            conj_ok = false;
                            break;
                        }
                    }
                    if (conj_ok) {
                        used_d[d0] = true;
                        used_d[d1] = true;
                        plan->frob16_pair_x[npairs] = static_cast<uint8_t>(d0);
                        plan->frob16_pair_y[npairs] = static_cast<uint8_t>(d1);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            plan->frob16_c16_pair[j][npairs] = plan->c16[j][d0];
                            plan->frob16_c8_b[j][npairs]     = static_cast<uint8_t>((plan->c16[j][d0] >> 8u) & 0xFFu);
                        }
                        ++npairs;
                        break;
                    }
                }
            }
            plan->frob16_has_conj_pairs = (npairs == 16u) ? 1u : 0u;
            return LYNX_SUCCESS;
        }
        case LRC_VAR_ARENA_D32_TRANSPOSE:
            init_transpose_plan(plan, false, 4u);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_A32_TRANSPOSE:
            init_transpose_plan(plan, true, 4u);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_D64_TRANSPOSE:
            init_transpose_plan(plan, false, 8u);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_A64_TRANSPOSE:
            init_transpose_plan(plan, true, 8u);
            return LYNX_SUCCESS;
        default:
            return LYNX_UNSUPPORTED;
    }
}

LynxResult encode_challenger(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    switch (plan->variant) {
        case LRC_VAR_ARENA_AS_PACK4_LW:
            encode_as_pack4_lw_fast(plan, kt, data_shards, local_parities, global_parities, shard_bytes, ws);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_AS_PACK4_RF:
            encode_as_pack4_rf_matvec(plan, kt, data_shards, local_parities, global_parities, shard_bytes, ws, ws_bytes);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_FROB16_ONDEMAND:
        case LRC_VAR_ARENA_FROB16_ORBIT_SORTED: {
            if (plan->frob16_has_conj_pairs != 0u &&
                kt.frob16_conj136_prep != nullptr &&
                kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI) {
                /* L8 (Round 2): Exact 136-byte-product fused conjugate-pair + local-parity projection!
                 * Pre-scales t1 = 0x20 * s1 ONCE per pair (8 byte products across 16 pairs), accumulates
                 * local_parities[0..3] from the same L1d loads, and evaluates all 4 global parities via
                 * ONE 4x32 GF(2^8) matvec (128 byte products -> 136 total vs 192 baseline = -29.17%!). */
                uint8_t mat8_uv[4 * 32];
                for (uint32_t j = 0u; j < 4u; ++j) {
                    for (uint32_t p = 0u; p < 16u; ++p) {
                        mat8_uv[j * 32u + p]       = static_cast<uint8_t>(plan->frob16_c16_pair[j][p] & 0xFFu);
                        mat8_uv[j * 32u + 16u + p] = plan->frob16_c8_b[j][p];
                    }
                }
                static constexpr std::size_t kConj136StripB = 256u;
                alignas(64) uint8_t uv_storage[32][kConj136StripB];
                uint8_t* uv_rw[32];
                const uint8_t* uv_ro[32];
                for (uint32_t i = 0u; i < 32u; ++i) {
                    uv_rw[i] = uv_storage[i];
                    uv_ro[i] = uv_storage[i];
                }
                const std::size_t strip_b = kConj136StripB;
                for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
                    const std::size_t rem = shard_bytes - off;
                    const std::size_t len = (rem < strip_b) ? rem : strip_b;
                    const uint8_t* in32[32];
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        in32[d] = data_shards[d] + off;
                    }
                    kt.frob16_conj136_prep(in32, plan->frob16_pair_x, plan->frob16_pair_y,
                                           local_parities, off, uv_rw, len);
                    uint8_t* out4[4] = {
                        global_parities[0] + off, global_parities[1] + off,
                        global_parities[2] + off, global_parities[3] + off
                    };
                    kt.gf8_matvec(mat8_uv, 4u, 32u, uv_ro, out4, len, false);
                }
                return LYNX_SUCCESS;
            }
            uint16_t mat[4 * 32];
            for (uint32_t j = 0u; j < 4u; ++j) {
                std::memcpy(&mat[j * 32u], plan->c16[j], 32u * sizeof(uint16_t));
            }
            const std::size_t strip_b = 16384u;
            for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
                const std::size_t rem = shard_bytes - off;
                const std::size_t len = (rem < strip_b) ? rem : strip_b;
                const uint8_t* in32[32];
                for (uint32_t d = 0u; d < 32u; ++d) {
                    in32[d] = data_shards[d] + off;
                }
                for (uint32_t g = 0u; g < 4u; ++g) {
                    kt.xor_multi_region(local_parities[g] + off, in32 + 8u * g, 8u, len, false);
                }
                uint8_t* out4[4] = {
                    global_parities[0] + off, global_parities[1] + off,
                    global_parities[2] + off, global_parities[3] + off
                };
                kt.gf16_matvec(mat, 4u, 32u, in32, out4, len, false);
            }
            return LYNX_SUCCESS;
        }
        case LRC_VAR_ARENA_D32_TRANSPOSE:
        case LRC_VAR_ARENA_A32_TRANSPOSE:
        case LRC_VAR_ARENA_D64_TRANSPOSE:
        case LRC_VAR_ARENA_A64_TRANSPOSE:
            encode_transpose_stripe(plan, kt, data_shards, local_parities, global_parities, shard_bytes, ws, ws_bytes);
            return LYNX_SUCCESS;
        default:
            return LYNX_UNSUPPORTED;
    }
}

LynxResult verify_challenger(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    if (plan->variant == LRC_VAR_ARENA_D32_TRANSPOSE ||
        plan->variant == LRC_VAR_ARENA_A32_TRANSPOSE ||
        plan->variant == LRC_VAR_ARENA_D64_TRANSPOSE ||
        plan->variant == LRC_VAR_ARENA_A64_TRANSPOSE) {
        return verify_transpose_stripe(plan, kt, all_shards, shard_bytes, ws);
    }

    const std::size_t stride = round_up_64(shard_bytes);
    uint8_t* tmp_l[4];
    uint8_t* tmp_g[4];
    for (uint32_t g = 0u; g < plan->l; ++g) {
        tmp_l[g] = ws + static_cast<std::size_t>(g) * stride;
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        tmp_g[j] = ws + static_cast<std::size_t>(plan->l + j) * stride;
    }
    uint8_t* enc_ws = ws + static_cast<std::size_t>(plan->l + plan->r) * stride;
    const std::size_t rem_ws = ws_bytes - static_cast<std::size_t>(plan->l + plan->r) * stride;

    const LynxResult er = encode_challenger(plan, kt, all_shards, tmp_l, tmp_g, shard_bytes, enc_ws, rem_ws);
    if (er != LYNX_SUCCESS) {
        return er;
    }
    uint8_t diff = 0u;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        const uint8_t* exp = all_shards[plan->k + g];
        for (std::size_t b = 0u; b < shard_bytes; ++b) {
            diff = static_cast<uint8_t>(diff | (tmp_l[g][b] ^ exp[b]));
        }
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        const uint8_t* exp = all_shards[plan->k + plan->l + j];
        for (std::size_t b = 0u; b < shard_bytes; ++b) {
            diff = static_cast<uint8_t>(diff | (tmp_g[j][b] ^ exp[b]));
        }
    }
    return (diff == 0u) ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
}

LynxResult plan_repair_challenger(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept {
    switch (plan->variant) {
        case LRC_VAR_ARENA_AS_PACK4_LW:
        case LRC_VAR_ARENA_AS_PACK4_RF:
            return plan_repair_as4(plan, erased_nodes, erased_count, out_rp);
        case LRC_VAR_ARENA_FROB16_ONDEMAND:
        case LRC_VAR_ARENA_FROB16_ORBIT_SORTED:
            return plan_repair_frob16(plan, erased_nodes, erased_count, out_rp);
        case LRC_VAR_ARENA_D32_TRANSPOSE:
        case LRC_VAR_ARENA_A32_TRANSPOSE:
        case LRC_VAR_ARENA_D64_TRANSPOSE:
        case LRC_VAR_ARENA_A64_TRANSPOSE:
            return plan_repair_transpose(plan, erased_nodes, erased_count, out_rp);
        default:
            return LYNX_UNSUPPORTED;
    }
}

LynxResult repair_challenger_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    switch (plan->variant) {
        case LRC_VAR_ARENA_AS_PACK4_LW:
        case LRC_VAR_ARENA_AS_PACK4_RF:
            return repair_as4_subpackets(plan, kt, rp, helper_packets, out_recovered, shard_bytes, ws, ws_bytes);
        case LRC_VAR_ARENA_FROB16_ONDEMAND:
            return solve_frob16_core(plan, nullptr, kt, rp, helper_packets, out_recovered, shard_bytes, ws);
        case LRC_VAR_ARENA_FROB16_ORBIT_SORTED:
            if (plan->frob16_orbit_table == nullptr) {
                return LYNX_NOT_INITIALIZED;
            }
            if (!frob16_orbit_table_valid(plan->frob16_orbit_table) ||
                plan->frob16_seed != static_cast<uint32_t>(plan->frob16_orbit_table->seed_kind)) {
                return LYNX_INVALID_ARGUMENT;
            }
            return solve_frob16_core(plan, plan->frob16_orbit_table, kt, rp, helper_packets, out_recovered, shard_bytes, ws);
        case LRC_VAR_ARENA_D32_TRANSPOSE:
        case LRC_VAR_ARENA_A32_TRANSPOSE:
        case LRC_VAR_ARENA_D64_TRANSPOSE:
        case LRC_VAR_ARENA_A64_TRANSPOSE:
            return repair_transpose_subpackets(plan, kt, rp, helper_packets, out_recovered, shard_bytes, ws, ws_bytes);
        default:
            return LYNX_UNSUPPORTED;
    }
}

/* ========================================================================== */
/* Public FROB16 251,895-Orbit Compact Sorted Table & C_j Transport API       */
/* ========================================================================== */

std::size_t frob16_orbit_storage_bytes(Frob16KeyMode key_mode) noexcept {
    const std::size_t inv_bytes = static_cast<std::size_t>(kFrob16OrbitCount) * 16u * sizeof(uint16_t);
    if (key_mode == FROB16_KEY_5B_PACKED) {
        const std::size_t key_bytes = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * 5u);
        return key_bytes + inv_bytes + 64u;
    }
    if (key_mode == FROB16_KEY_8B_U64) {
        const std::size_t key_bytes = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * 8u);
        return key_bytes + inv_bytes + 64u;
    }
    return 0u;
}

std::size_t frob16_orbit_build_scratch_bytes() noexcept {
    const std::size_t masks_bytes = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * sizeof(uint64_t));
    const std::size_t perm_bytes  = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * sizeof(uint32_t));
    const std::size_t invs_bytes  = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * 16u * sizeof(uint16_t));
    return masks_bytes + 2u * perm_bytes + invs_bytes + 64u;
}

LynxResult frob16_orbit_table_build(
    Frob16SeedKind    seed_kind,
    Frob16KeyMode     key_mode,
    void*             storage,
    std::size_t       storage_bytes,
    void*             scratch,
    std::size_t       scratch_bytes,
    Frob16OrbitTable* out_table,
    lynx_hash_t*      out_rep_inv_sha256) noexcept {
    if (out_table == nullptr || storage == nullptr || scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (seed_kind != FROB16_SEED_KUMMER_VK &&
        seed_kind != FROB16_SEED_RATIONAL_V0 &&
        seed_kind != FROB16_SEED_GENUS1_ES) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (key_mode != FROB16_KEY_5B_PACKED && key_mode != FROB16_KEY_8B_U64) {
        return LYNX_INVALID_ARGUMENT;
    }
    const std::size_t need_st = frob16_orbit_storage_bytes(key_mode);
    const std::size_t need_sc = frob16_orbit_build_scratch_bytes();
    if (!span_valid(storage, storage_bytes) || !span_valid(scratch, scratch_bytes) ||
        !span_valid(out_table, sizeof(*out_table)) ||
        (out_rep_inv_sha256 != nullptr && !span_valid(out_rep_inv_sha256, sizeof(*out_rep_inv_sha256)))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (storage_bytes < need_st) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    if (scratch_bytes < need_sc) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (spans_overlap(storage, storage_bytes, scratch, scratch_bytes) ||
        spans_overlap(storage, storage_bytes, out_table, sizeof(*out_table)) ||
        spans_overlap(scratch, scratch_bytes, out_table, sizeof(*out_table))) {
        return LYNX_OVERLAP;
    }
    if (out_rep_inv_sha256 != nullptr) {
        if (spans_overlap(storage, storage_bytes, out_rep_inv_sha256, sizeof(*out_rep_inv_sha256)) ||
            spans_overlap(scratch, scratch_bytes, out_rep_inv_sha256, sizeof(*out_rep_inv_sha256)) ||
            spans_overlap(out_table, sizeof(*out_table), out_rep_inv_sha256, sizeof(*out_rep_inv_sha256))) {
            return LYNX_OVERLAP;
        }
    }

    std::size_t st_avail = 0u;
    std::size_t sc_avail = 0u;
    uint8_t* st_base = align_up_64(storage, storage_bytes, &st_avail);
    uint8_t* sc_base = align_up_64(scratch, scratch_bytes, &sc_avail);
    if (st_base == nullptr) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    if (sc_base == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    /* Partition scratch: masks_burnside[251895], perm_a[251895], perm_b[251895], invs_burnside[251895 * 16] */
    const std::size_t masks_sz = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * sizeof(uint64_t));
    const std::size_t perm_sz  = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * sizeof(uint32_t));
    uint64_t* masks_burnside = start_u64_array(sc_base, kFrob16OrbitCount);
    uint32_t* perm_a         = start_u32_array(sc_base + masks_sz, kFrob16OrbitCount);
    uint32_t* perm_b         = start_u32_array(sc_base + masks_sz + perm_sz, kFrob16OrbitCount);
    uint16_t* invs_burnside  = start_u16_array(sc_base + masks_sz + 2u * perm_sz, static_cast<std::size_t>(kFrob16OrbitCount) * 16u);

    /* Exact Burnside bucket offsets for orbit lengths w in {1, 4, 8, 16}:
     * {1: 1, 4: 10, 8: 502, 16: 251382} */
    uint32_t bucket_pos[4] = {0u, 1u, 11u, 513u};
    static const uint32_t kBucketEnd[4] = {1u, 11u, 513u, kFrob16OrbitCount};

    /* Precompute combination masks C(9, k+1) for k = 1..4 and C(4, k) for k = 1..4 */
    uint16_t grp_combs[5][126];
    uint32_t grp_comb_len[5] = {0u, 0u, 0u, 0u, 0u};
    uint16_t glob_combs[5][6];
    uint32_t glob_comb_len[5] = {0u, 0u, 0u, 0u, 0u};
    for (uint32_t k = 1u; k <= 4u; ++k) {
        grp_comb_len[k]  = gen_comb_masks(9u, k + 1u, grp_combs[k]);
        glob_comb_len[k] = gen_comb_masks(4u, k, glob_combs[k]);
    }

    /* Enumerate compositions (c0, c1, c2, c3, cg) summing to 4 in exact lex order */
    for (uint32_t c0 = 0u; c0 <= 4u; ++c0) {
        for (uint32_t c1 = 0u; c1 <= 4u - c0; ++c1) {
            for (uint32_t c2 = 0u; c2 <= 4u - c0 - c1; ++c2) {
                for (uint32_t c3 = 0u; c3 <= 4u - c0 - c1 - c2; ++c3) {
                    const uint32_t cg = 4u - c0 - c1 - c2 - c3;
                    const uint32_t c4[4] = {c0, c1, c2, c3};
                    /* Check c4 is rotation-minimal */
                    bool rot_min = true;
                    for (uint32_t sh = 1u; sh < 4u; ++sh) {
                        const uint32_t rot[4] = {
                            c4[sh % 4u], c4[(sh + 1u) % 4u], c4[(sh + 2u) % 4u], c4[(sh + 3u) % 4u]
                        };
                        if (c4_lex_less(rot, c4)) {
                            rot_min = false;
                            break;
                        }
                    }
                    if (!rot_min) {
                        continue;
                    }

                    /* Active modes in exact order g = 0, 1, 2, 3, 4 (modes[0] varies fastest!) */
                    uint32_t comp[5] = {c0, c1, c2, c3, cg};
                    uint32_t m_g[5];
                    uint32_t m_len[5];
                    uint32_t m_cnt = 0u;
                    uint32_t m_tot = 1u;
                    for (uint32_t g = 0u; g < 5u; ++g) {
                        if (comp[g] > 0u) {
                            m_g[m_cnt]   = g;
                            m_len[m_cnt] = (g == 4u) ? glob_comb_len[comp[g]] : grp_comb_len[comp[g]];
                            m_tot *= m_len[m_cnt];
                            ++m_cnt;
                        }
                    }

                    /* Precompute which steps in 1..16 preserve c4 */
                    bool same_rot[17];
                    for (uint32_t step = 1u; step <= 16u; ++step) {
                        const uint32_t base = (4u - (step % 4u)) % 4u;
                        const uint32_t rot[4] = {
                            c4[base], c4[(base + 1u) % 4u], c4[(base + 2u) % 4u], c4[(base + 3u) % 4u]
                        };
                        same_rot[step] = c4_equal(rot, c4);
                    }

                    for (uint32_t q = 0u; q < m_tot; ++q) {
                        uint32_t rem_q = q;
                        uint64_t x = 0u;
                        for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                            const uint32_t idx = rem_q % m_len[mi];
                            rem_q /= m_len[mi];
                            const uint32_t g = m_g[mi];
                            if (g == 4u) {
                                x |= (static_cast<uint64_t>(glob_combs[comp[4]][idx]) << 36u);
                            } else {
                                x |= (static_cast<uint64_t>(grp_combs[comp[g]][idx]) << (9u * g));
                            }
                        }
                        bool good = true;
                        uint32_t orbit_len = 0u;
                        uint64_t u = x;
                        for (uint32_t step = 1u; step <= 16u; ++step) {
                            u = frob16_step_mask(u);
                            if (same_rot[step] && u < x) {
                                good = false;
                                break;
                            }
                            if (orbit_len == 0u && u == x) {
                                orbit_len = step;
                            }
                        }
                        if (!good) {
                            continue;
                        }
                        uint32_t b_idx = 3u;
                        if (orbit_len == 1u) {
                            b_idx = 0u;
                        } else if (orbit_len == 4u) {
                            b_idx = 1u;
                        } else if (orbit_len == 8u) {
                            b_idx = 2u;
                        } else if (orbit_len == 16u) {
                            b_idx = 3u;
                        } else {
                            return LYNX_INTERNAL_ERROR;
                        }
                        if (bucket_pos[b_idx] >= kBucketEnd[b_idx]) {
                            return LYNX_INTERNAL_ERROR;
                        }
                        masks_burnside[bucket_pos[b_idx]++] = x;
                    }
                }
            }
        }
    }

    if (bucket_pos[0] != kBucketEnd[0] || bucket_pos[1] != kBucketEnd[1] ||
        bucket_pos[2] != kBucketEnd[2] || bucket_pos[3] != kBucketEnd[3]) {
        return LYNX_INTERNAL_ERROR;
    }

    /* Build chart & invert all 251,895 representative 4x4 matrices in exact Burnside order */
    uint16_t chart[4][9][4];
    build_frob16_chart(seed_kind, chart);

    integrity::Sha256Ctx sha;
    if (out_rep_inv_sha256 != nullptr) {
        integrity::sha256_init(&sha);
    }

    for (uint32_t i = 0u; i < kFrob16OrbitCount; ++i) {
        uint16_t mat16[16];
        uint16_t* inv16 = invs_burnside + static_cast<std::size_t>(i) * 16u;
        build_chord_mat_from_mask(chart, masks_burnside[i], mat16);
        if (!mat_inv_gf16(mat16, inv16, 4u)) {
            return LYNX_INTERNAL_ERROR;
        }
        if (out_rep_inv_sha256 != nullptr) {
            uint8_t le32[32];
            for (uint32_t k = 0u; k < 16u; ++k) {
                le32[2u * k]      = static_cast<uint8_t>(inv16[k] & 0xFFu);
                le32[2u * k + 1u] = static_cast<uint8_t>((inv16[k] >> 8u) & 0xFFu);
            }
            integrity::sha256_update(&sha, le32, 32u);
        }
    }
    if (out_rep_inv_sha256 != nullptr) {
        integrity::sha256_final(&sha, out_rep_inv_sha256->bytes);
    }

    /* Radix-sort permutation by 40-bit mask for O(log N) binary search */
    radix_sort_perm_40bit(masks_burnside, perm_a, perm_b, kFrob16OrbitCount);

    /* Pack sorted keys & inverses into caller storage */
    std::memset(out_table, 0, sizeof(*out_table));
    out_table->magic         = kFrob16OrbitMagic;
    out_table->seed_kind     = seed_kind;
    out_table->key_mode      = key_mode;
    out_table->orbit_count   = kFrob16OrbitCount;
    out_table->storage_base  = storage;
    out_table->storage_bytes = storage_bytes;
    std::memcpy(out_table->chart, chart, sizeof(chart));

    if (key_mode == FROB16_KEY_5B_PACKED) {
        const std::size_t key_sz = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * 5u);
        uint8_t* dst_keys  = st_base;
        uint16_t* dst_invs = start_u16_array(st_base + key_sz, static_cast<std::size_t>(kFrob16OrbitCount) * 16u);
        for (uint32_t i = 0u; i < kFrob16OrbitCount; ++i) {
            const uint32_t src_i = perm_a[i];
            write_key_5b(dst_keys, i, masks_burnside[src_i]);
            std::memcpy(
                dst_invs + static_cast<std::size_t>(i) * 16u,
                invs_burnside + static_cast<std::size_t>(src_i) * 16u,
                16u * sizeof(uint16_t));
        }
        out_table->keys_5b       = dst_keys;
        out_table->keys_8b       = nullptr;
        out_table->invs          = dst_invs;
        out_table->logical_bytes = static_cast<std::size_t>(kFrob16OrbitCount) * 5u +
                                   static_cast<std::size_t>(kFrob16OrbitCount) * 32u; /* 9,320,115 B */
    } else {
        const std::size_t key_sz = round_up_64(static_cast<std::size_t>(kFrob16OrbitCount) * 8u);
        uint64_t* dst_keys = start_u64_array(st_base, kFrob16OrbitCount);
        uint16_t* dst_invs = start_u16_array(st_base + key_sz, static_cast<std::size_t>(kFrob16OrbitCount) * 16u);
        for (uint32_t i = 0u; i < kFrob16OrbitCount; ++i) {
            const uint32_t src_i = perm_a[i];
            dst_keys[i] = masks_burnside[src_i];
            std::memcpy(
                dst_invs + static_cast<std::size_t>(i) * 16u,
                invs_burnside + static_cast<std::size_t>(src_i) * 16u,
                16u * sizeof(uint16_t));
        }
        out_table->keys_5b       = nullptr;
        out_table->keys_8b       = dst_keys;
        out_table->invs          = dst_invs;
        out_table->logical_bytes = static_cast<std::size_t>(kFrob16OrbitCount) * 8u +
                                   static_cast<std::size_t>(kFrob16OrbitCount) * 32u; /* 10,075,800 B */
    }
    return LYNX_SUCCESS;
}

LynxResult lrc_plan_attach_frob16_orbit_table(
    LrcPlan*                plan,
    const Frob16OrbitTable* table) noexcept {
    if (!lrc_plan_valid(plan)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (plan->variant != LRC_VAR_ARENA_FROB16_ORBIT_SORTED &&
        plan->variant != LRC_VAR_ARENA_FROB16_ONDEMAND) {
        return LYNX_UNSUPPORTED;
    }
    if (table == nullptr) {
        plan->frob16_orbit_table = nullptr;
        return LYNX_SUCCESS;
    }
    if (!frob16_orbit_table_valid(table) ||
        plan->frob16_seed != static_cast<uint32_t>(table->seed_kind)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(plan, sizeof(*plan), table, sizeof(*table)) ||
        spans_overlap(plan, sizeof(*plan), table->storage_base, table->storage_bytes)) {
        return LYNX_OVERLAP;
    }
    plan->frob16_orbit_table = table;
    return LYNX_SUCCESS;
}

LynxResult frob16_orbit_lookup_inverse(
    const Frob16OrbitTable* table,
    uint64_t                erased_mask_40bit,
    uint16_t                out_row_inv[4][4],
    uint32_t*               out_frob_shift,
    bool*                   out_pivot_changed) noexcept {
    if (!frob16_orbit_table_valid(table) || out_row_inv == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const std::size_t out_inv_bytes = 16u * sizeof(uint16_t);
    if (!span_valid(out_row_inv, out_inv_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(out_row_inv, out_inv_bytes, table, sizeof(*table)) ||
        spans_overlap(out_row_inv, out_inv_bytes, table->storage_base, table->storage_bytes)) {
        return LYNX_OVERLAP;
    }
    if (out_frob_shift != nullptr) {
        if (!span_valid(out_frob_shift, sizeof(*out_frob_shift))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_frob_shift, sizeof(*out_frob_shift), table, sizeof(*table)) ||
            spans_overlap(out_frob_shift, sizeof(*out_frob_shift), table->storage_base, table->storage_bytes) ||
            spans_overlap(out_frob_shift, sizeof(*out_frob_shift), out_row_inv, out_inv_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    if (out_pivot_changed != nullptr) {
        if (!span_valid(out_pivot_changed, sizeof(*out_pivot_changed))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_pivot_changed, sizeof(*out_pivot_changed), table, sizeof(*table)) ||
            spans_overlap(out_pivot_changed, sizeof(*out_pivot_changed), table->storage_base, table->storage_bytes) ||
            spans_overlap(out_pivot_changed, sizeof(*out_pivot_changed), out_row_inv, out_inv_bytes) ||
            (out_frob_shift != nullptr &&
             spans_overlap(out_pivot_changed, sizeof(*out_pivot_changed), out_frob_shift, sizeof(*out_frob_shift)))) {
            return LYNX_OVERLAP;
        }
    }
    if (!mask40_is_valid_cost4(erased_mask_40bit)) {
        return LYNX_UNCORRECTABLE;
    }

    /* Find canonical orbit representative (lex-minimal c4 first, then min 40-bit mask)
     * and the minimal forward shift_j in [0, orbit_len - 1] with frob^j(rep) == target. */
    uint64_t rep_mask  = erased_mask_40bit;
    uint32_t best_c4[4];
    mask40_cost_tuple(erased_mask_40bit, best_c4, nullptr);
    uint32_t best_step = 0u; /* largest s in 1..15 with frob_step^s(target) == rep (0 if target == rep) */

    uint64_t cur = erased_mask_40bit;
    for (uint32_t s = 1u; s < 16u; ++s) {
        cur = frob16_step_mask(cur);
        uint32_t cur_c4[4];
        mask40_cost_tuple(cur, cur_c4, nullptr);
        if (c4_lex_less(cur_c4, best_c4) || (c4_equal(cur_c4, best_c4) && cur < rep_mask)) {
            std::memcpy(best_c4, cur_c4, sizeof(best_c4));
            rep_mask  = cur;
            best_step = s;
        } else if (best_step != 0u && cur == rep_mask) {
            best_step = s; /* On orbits of length 4 or 8, largest s gives minimal shift_j = 16 - s */
        }
    }
    const uint32_t shift_j = (16u - best_step) % 16u; /* frob_step^j(rep_mask) == erased_mask_40bit */

    /* Binary search rep_mask in sorted keys (<= 18 iterations) */
    uint32_t lo = 0u;
    uint32_t hi = table->orbit_count;
    uint32_t found_idx = kFrob16OrbitCount;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t mk  = (table->key_mode == FROB16_KEY_5B_PACKED)
            ? read_key_5b(table->keys_5b, mid)
            : table->keys_8b[mid];
        if (mk == rep_mask) {
            found_idx = mid;
            break;
        }
        if (mk < rep_mask) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (found_idx == kFrob16OrbitCount) {
        return LYNX_INTERNAL_ERROR;
    }

    const uint16_t* a_inv = table->invs + static_cast<std::size_t>(found_idx) * 16u;
    if (shift_j == 0u) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                out_row_inv[r][c] = a_inv[r * 4u + c];
            }
        }
        if (out_frob_shift != nullptr) {
            *out_frob_shift = 0u;
        }
        if (out_pivot_changed != nullptr) {
            *out_pivot_changed = false;
        }
        return LYNX_SUCCESS;
    }

    /* Full canonical Frobenius transport + minimum-slot pivot-change & column-reordering C_j:
     * A' = L * F^j(A) * C  ==>  (A')^{-1} = C^{-1} * F^j(A^{-1}) * L^{-1}. */
    Frob16RowTag src_rows[4];
    Frob16RowTag tgt_rows[4];
    extract_frob16_rows(rep_mask, src_rows);
    extract_frob16_rows(erased_mask_40bit, tgt_rows);

    static const uint8_t kS4[9] = {0u, 2u, 3u, 4u, 1u, 6u, 7u, 8u, 5u};
    Frob16RowTag trans_src[4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (src_rows[r].is_glob) {
            trans_src[r] = {true, (src_rows[r].g + shift_j) % 4u, 0u, 0u};
        } else {
            const uint32_t wraps = (src_rows[r].g + shift_j) / 4u;
            const uint32_t ng    = (src_rows[r].g + shift_j) % 4u;
            uint32_t ns          = src_rows[r].s;
            uint32_t npiv        = src_rows[r].piv;
            for (uint32_t w = 0u; w < wraps; ++w) {
                ns   = kS4[ns];
                npiv = kS4[npiv];
            }
            trans_src[r] = {false, ng, ns, npiv};
        }
    }

    uint8_t l_mat[4][4];
    std::memset(l_mat, 0, sizeof(l_mat));
    bool p_chg = false;
    for (uint32_t rt = 0u; rt < 4u; ++rt) {
        if (tgt_rows[rt].is_glob) {
            for (uint32_t rs = 0u; rs < 4u; ++rs) {
                if (trans_src[rs].is_glob && trans_src[rs].g == tgt_rows[rt].g) {
                    l_mat[rt][rs] = 1u;
                    break;
                }
            }
        } else {
            for (uint32_t rs = 0u; rs < 4u; ++rs) {
                if (!trans_src[rs].is_glob && trans_src[rs].g == tgt_rows[rt].g) {
                    if (trans_src[rs].piv != tgt_rows[rt].piv) {
                        p_chg = true;
                    }
                    if (trans_src[rs].s == tgt_rows[rt].s) {
                        l_mat[rt][rs] ^= 1u;
                    }
                    if (trans_src[rs].s == tgt_rows[rt].piv) {
                        l_mat[rt][rs] ^= 1u;
                    }
                }
            }
        }
    }

    uint8_t l_inv[4][4];
    if (!mat_inv_gf2_4x4(l_mat, l_inv)) {
        return LYNX_INTERNAL_ERROR;
    }

    /* Apply F^j to A_inv and cyclic row roll by +j % 4 (C^{-1}) */
    uint16_t cinv_finv[4][4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t nr = (r + shift_j) % 4u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            cinv_finv[nr][c] = gf16_frob_s(a_inv[r * 4u + c], shift_j);
        }
    }

    /* Right-multiply by binary L_inv */
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint16_t acc = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (l_inv[k][c] != 0u) {
                    acc = static_cast<uint16_t>(acc ^ cinv_finv[r][k]);
                }
            }
            out_row_inv[r][c] = acc;
        }
    }
    if (out_frob_shift != nullptr) {
        *out_frob_shift = shift_j;
    }
    if (out_pivot_changed != nullptr) {
        *out_pivot_changed = p_chg;
    }
    return LYNX_SUCCESS;
}

LynxResult lrc_decode_erased_frob16_orbit(
    const LrcPlan*          plan,
    const Frob16OrbitTable* table,
    const KernelTable*      kt,
    const uint32_t*         erased_nodes,
    uint32_t                erased_count,
    const uint8_t* const*   in_shards,
    uint8_t* const*         out_recovered,
    std::size_t             shard_bytes,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || !frob16_orbit_table_valid(table) ||
        erased_nodes == nullptr || in_shards == nullptr || out_recovered == nullptr || workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (plan->variant != LRC_VAR_ARENA_FROB16_ORBIT_SORTED &&
        plan->variant != LRC_VAR_ARENA_FROB16_ONDEMAND) {
        return LYNX_UNSUPPORTED;
    }
    if (plan->frob16_seed != static_cast<uint32_t>(table->seed_kind)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (shard_bytes == 0u || (shard_bytes % plan->symbol_bytes) != 0u) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_DECODE, shard_bytes);
    if (need_ws == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (!span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    /* Validate erased_nodes range/uniqueness before over-capacity rejection */
    if (erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_count > 40u) {
        return LYNX_UNCORRECTABLE;
    }
    const std::size_t erased_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);
    const std::size_t in_arr_bytes     = 40u * sizeof(const uint8_t*);
    const std::size_t out_arr_bytes    = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
    if (!span_valid(erased_nodes, erased_arr_bytes) ||
        !span_valid(in_shards, in_arr_bytes) ||
        !span_valid(out_recovered, out_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }

    bool seen[40];
    std::memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (erased_nodes[i] >= 40u || seen[erased_nodes[i]]) {
            return LYNX_INVALID_ARGUMENT;
        }
        seen[erased_nodes[i]] = true;
    }
    if (erased_count > 8u) {
        return LYNX_UNCORRECTABLE;
    }

    LrcRepairPlan rp;
    const LynxResult pr = plan_repair_frob16(plan, erased_nodes, erased_count, &rp);
    if (pr != LYNX_SUCCESS) {
        return pr;
    }

    const KernelTable& kref = resolve_kt(kt);
    const Frob16OrbitTable* att_tbl =
        (plan->frob16_orbit_table != nullptr && plan->frob16_orbit_table != table)
            ? plan->frob16_orbit_table
            : nullptr;

    /* Validate workspace disjointness from all live metadata & table backing storage */
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, table, sizeof(*table)) ||
        spans_overlap(workspace, workspace_bytes, table->storage_base, table->storage_bytes) ||
        (att_tbl != nullptr &&
         (spans_overlap(workspace, workspace_bytes, att_tbl, sizeof(*att_tbl)) ||
          spans_overlap(workspace, workspace_bytes, att_tbl->storage_base, att_tbl->storage_bytes))) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, erased_nodes, erased_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, in_shards, in_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, out_recovered, out_arr_bytes)) {
        return LYNX_OVERLAP;
    }

    /* Validate output spans & complete disjointness from metadata, table storage, inputs & workspace */
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (out_recovered[i] == nullptr || !span_valid(out_recovered[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_recovered[i], shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, plan, sizeof(*plan)) ||
            spans_overlap(out_recovered[i], shard_bytes, table, sizeof(*table)) ||
            spans_overlap(out_recovered[i], shard_bytes, table->storage_base, table->storage_bytes) ||
            (att_tbl != nullptr &&
             (spans_overlap(out_recovered[i], shard_bytes, att_tbl, sizeof(*att_tbl)) ||
              spans_overlap(out_recovered[i], shard_bytes, att_tbl->storage_base, att_tbl->storage_bytes))) ||
            spans_overlap(out_recovered[i], shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(out_recovered[i], shard_bytes, erased_nodes, erased_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, in_shards, in_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, out_recovered, out_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = i + 1u; j < erased_count; ++j) {
            if (spans_overlap(out_recovered[i], shard_bytes, out_recovered[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    /* Whole-shard contract: EVERY non-erased, non-null in_shards[nd] (even if unrequested by rp.helper_mask)
     * must be span-valid and strictly disjoint from workspace and all out_recovered[i]! */
    for (uint32_t nd = 0u; nd < 40u; ++nd) {
        if (seen[nd] || in_shards[nd] == nullptr) {
            continue;
        }
        if (!span_valid(in_shards[nd], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(in_shards[nd], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (spans_overlap(out_recovered[i], shard_bytes, in_shards[nd], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    /* Availability check remains strictly conditional on rp.helper_mask */
    for (uint32_t nd = 0u; nd < 40u; ++nd) {
        if (rp.helper_mask[nd] != 0u && in_shards[nd] == nullptr) {
            return LYNX_NEED_MORE_DATA;
        }
    }

    std::size_t avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    return solve_frob16_core(plan, table, kref, rp, in_shards, out_recovered, shard_bytes, ws);
}

} // namespace lrc
} // namespace lynx_internal
