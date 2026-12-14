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
    uint8_t a = 49u, b = 216u, c = 143u, d = 205u;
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
        static const uint8_t kScales13[4] = {176u, 225u, 1u, 1u};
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
            {    1u, 15162u, 14906u, 256u},
            {    1u, 14848u, 14849u, 256u},
            {14848u, 15104u,     1u, 256u},
            {  256u, 14848u, 14849u,   1u}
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
        /* 5-class Simplex lambda = 512 (= 2*theta) with d = (117, 252, 232, 97) & E_printed */
        static const uint8_t kD[4] = {117u, 252u, 232u, 97u};
        static const uint8_t kE[4][4] = {
            {181u, 205u, 0u,  0u},
            {  0u, 205u, 8u,  0u},
            {  0u,   0u, 8u, 94u},
            {113u,   0u, 0u, 188u}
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

/* Exact 16G/98X encoder for AS_PACK4_LW routed 100% through A1 KernelTable */
void encode_as_pack4_lw_fast(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;
    const std::size_t stride    = round_up_64(pkt_bytes);
    uint8_t* wires19 = ws;
    uint8_t* r_buf   = ws + 19u * stride;
    uint8_t* a_buf   = ws + 20u * stride;
    uint8_t* b_buf   = ws + 21u * stride;

    /* Cbits tables for cls_j = 0..3 matching G16 exactly:
     * cls 0: R={0},      A={1,3},  C={1,2},  w=14906
     * cls 1: R={4,6},    A={7},    C={5,6},  w=14848
     * cls 2: R={10},     A={9,11}, C={8,9},  w=14848
     * cls 3: R={14,15},  A={12},   C={13,14},w=14848 */
    static const uint8_t kRIdx[4][2] = {{0u, 255u}, {4u, 6u}, {10u, 255u}, {14u, 15u}};
    static const uint8_t kAIdx[4][2] = {{1u, 3u},   {7u, 255u}, {9u, 11u}, {12u, 255u}};
    static const uint8_t kCIdx[4][2] = {{1u, 2u},   {5u, 6u}, {8u, 9u},    {13u, 14u}};
    static const uint16_t kW[4]      = {14906u, 14848u, 14848u, 14848u};

    /* Pass 1: Run 13G/80X per logical sub-packet t = 0..3 directly into global_parities[j]@t and local_parities[g]@t */
    for (uint32_t t = 0u; t < 4u; ++t) {
        const std::size_t phys_off = static_cast<std::size_t>(plan->pkt_to_phys[t]) * pkt_bytes;
        const uint8_t* in16[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            in16[i] = data_shards[i] + phys_off;
        }
        uint8_t* out_g4[4];
        for (uint32_t j = 0u; j < 4u; ++j) {
            out_g4[j] = global_parities[j] + phys_off;
        }
        uint8_t* out_l2[2];
        out_l2[0] = local_parities[0] + phys_off;
        out_l2[1] = local_parities[1] + phys_off;
        eval_13g_80x_plane(kt, in16, out_g4, out_l2, pkt_bytes, wires19);
    }

    /* Pass 2: Add off-diagonal B_corr[p_idx][cls_j] (cls_j != p_idx) into global_parities[p_idx]@cls_j */
    for (uint32_t p_idx = 0u; p_idx < 4u; ++p_idx) {
        const std::size_t p_phys_off = static_cast<std::size_t>(plan->pkt_to_phys[p_idx]) * pkt_bytes;
        for (uint32_t cls_j = 0u; cls_j < 4u; ++cls_j) {
            if (cls_j == p_idx) {
                continue;
            }
            const std::size_t dst_off = static_cast<std::size_t>(plan->pkt_to_phys[cls_j]) * pkt_bytes;
            uint8_t* dst = global_parities[p_idx] + dst_off;

            /* R */
            std::memcpy(r_buf, data_shards[kRIdx[cls_j][0]] + p_phys_off, pkt_bytes);
            if (kRIdx[cls_j][1] != 255u) {
                kt.xor_acc(r_buf, data_shards[kRIdx[cls_j][1]] + p_phys_off, pkt_bytes);
            }
            /* A */
            std::memcpy(a_buf, data_shards[kAIdx[cls_j][0]] + p_phys_off, pkt_bytes);
            if (kAIdx[cls_j][1] != 255u) {
                kt.xor_acc(a_buf, data_shards[kAIdx[cls_j][1]] + p_phys_off, pkt_bytes);
            }
            /* C */
            std::memcpy(b_buf, data_shards[kCIdx[cls_j][0]] + p_phys_off, pkt_bytes);
            if (kCIdx[cls_j][1] != 255u) {
                kt.xor_acc(b_buf, data_shards[kCIdx[cls_j][1]] + p_phys_off, pkt_bytes);
            }

            /* dst ^= R ^ 256*A ^ w*C over GF(2^16) */
            kt.xor_acc(dst, r_buf, pkt_bytes);
            kt.gf16_muladd(dst, a_buf, 256u, pkt_bytes);
            kt.gf16_muladd(dst, b_buf, kW[cls_j], pkt_bytes);
        }
    }
}

void encode_as_pack4_rf_matvec(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;
    const uint8_t* in64[64];
    for (uint32_t i = 0u; i < 16u; ++i) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            in64[4u * i + u] = data_shards[i] + static_cast<std::size_t>(plan->pkt_to_phys[u]) * pkt_bytes;
        }
    }
    uint16_t mat[24 * 64];
    uint8_t* out24[24];
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t row = 4u * j + u;
            std::memcpy(&mat[row * 64u], plan->as4_W[16u + j][u], 64u * sizeof(uint16_t));
            out24[row] = global_parities[j] + static_cast<std::size_t>(plan->pkt_to_phys[u]) * pkt_bytes;
        }
    }
    for (uint32_t g = 0u; g < 2u; ++g) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t row = 16u + 4u * g + u;
            std::memcpy(&mat[row * 64u], plan->as4_W[20u + g][u], 64u * sizeof(uint16_t));
            out24[row] = local_parities[g] + static_cast<std::size_t>(plan->pkt_to_phys[u]) * pkt_bytes;
        }
    }
    kt.gf16_matvec(mat, 24u, 64u, in64, out24, pkt_bytes, false);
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

    /* Verify exact row-space solvability via solve_rowspace_gf16 */
    uint16_t b_rows[64 * 64];
    uint16_t t_rows[24 * 64];
    uint16_t x_out[24 * 64];
    uint32_t num_h = 0u;
    for (uint32_t nd = 0u; nd < 22u; ++nd) {
        for (uint32_t u = 0u; u < 4u; ++u) {
            if (sel[nd][u] != 0u) {
                if (num_h >= 64u) {
                    return LYNX_UNCORRECTABLE;
                }
                std::memcpy(&b_rows[num_h * 64u], plan->as4_W[nd][u], 64u * sizeof(uint16_t));
                ++num_h;
            }
        }
    }
    uint32_t num_t = 0u;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t in_nd = as4_ext_to_int(erased_nodes[i]);
        for (uint32_t u = 0u; u < 4u; ++u) {
            std::memcpy(&t_rows[num_t * 64u], plan->as4_W[in_nd][u], 64u * sizeof(uint16_t));
            ++num_t;
        }
    }
    if (!solve_rowspace_gf16(b_rows, num_h, 64u, t_rows, num_t, x_out)) {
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

LynxResult repair_as4_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;
    uint16_t b_rows[64 * 64];
    uint16_t t_rows[24 * 64];
    uint16_t x_out[24 * 64];
    const uint8_t* in_pkts[64];
    uint8_t* out_pkts[24];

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
    kt.gf16_matvec(x_out, num_t, num_h, in_pkts, out_pkts, pkt_bytes, false);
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
    static const EcPt16 kP = {13u, 225u, false};
    static const EcPt16 kT = {45696u, 57606u, false};
    static const uint32_t kIdxs[9] = {0u, 1u, 47u, 16u, 38u, 2u, 43u, 32u, 25u};
    static const EcPt16 kUPts[4] = {
        { 13u, 224u, false},
        { 81u,  93u, false},
        {177u, 225u, false},
        {236u,  92u, false}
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
                {  1u,   1u,  1u, 225u},
                {  1u, 225u, 92u,   1u},
                {225u,   1u, 80u,   1u},
                { 92u,  80u,  1u,   1u}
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
                {  1u,   1u, 237u, 188u},
                { 80u,   1u, 188u,   1u},
                {  1u, 188u,   1u,  80u},
                {188u, 237u,   1u,   1u},
                { 92u, 236u,  12u,   1u}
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
        const uint32_t a_cls = gf8_pow_s(225u, is_all_sym ? g : (1u + g));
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

void bulk_tr_scale_add(
    const LrcPlan*     plan,
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           coeff,
    std::size_t        pkt_bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept {
    if (coeff == 0u) {
        return;
    }
    if (plan->base_field_bits == 16u) {
        bulk_gf64_scale_b_add(kt, dst, src, static_cast<uint16_t>(coeff), pkt_bytes);
    } else {
        bulk_gf256_scale_b_add(kt, dst, src, coeff, pkt_bytes, tmp_a, tmp_b);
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

void encode_transpose_stripe(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const uint32_t h         = plan->r;
    const uint32_t n_g       = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const std::size_t pkt_b  = shard_bytes / h;
    const std::size_t stride = round_up_64(pkt_b);

    /* Workspace layout:
     *   L_mat[h * h] : h*h * stride
     *   s1, s2       : 2 * stride
     *   tmp_a, b, c  : 3 * stride */
    uint8_t* l_mat = ws;
    uint8_t* s1    = l_mat + static_cast<std::size_t>(h * h) * stride;
    uint8_t* s2    = s1 + stride;
    uint8_t* tmp_a = s2 + stride;
    uint8_t* tmp_b = tmp_a + stride;
    uint8_t* tmp_c = tmp_b + stride;

    /* Zero global parities & accumulate ordinary scalar parities ord_P[j][t] directly into global_parities[j]@t */
    for (uint32_t j = 0u; j < h; ++j) {
        std::memset(global_parities[j], 0, shard_bytes);
    }
    for (uint32_t d = 0u; d < plan->k; ++d) {
        for (uint32_t t = 0u; t < h; ++t) {
            const uint8_t* src_p = data_shards[d] + static_cast<std::size_t>(t) * pkt_b;
            for (uint32_t j = 0u; j < h; ++j) {
                const uint32_t c = plan->c32[j][d];
                if (c != 0u) {
                    bulk_tr_scale_add(
                        plan, kt,
                        global_parities[j] + static_cast<std::size_t>(t) * pkt_b,
                        src_p, c, pkt_b, tmp_a, tmp_b);
                }
            }
        }
    }

    /* Compute L_mat[g][j] = sum_{data s in group g} raw_b[g][s] * D[g][s][j] */
    std::memset(l_mat, 0, static_cast<std::size_t>(h * h) * stride);
    const uint32_t g_start = (plan->is_all_symbol != 0u) ? 1u : 0u;
    for (uint32_t g = g_start; g < h; ++g) {
        for (uint32_t s = 1u; s < n_g; ++s) {
            const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
            const uint32_t b_c    = plan->tr_raw_b[g][s];
            if (b_c == 0u) {
                continue;
            }
            for (uint32_t j = 0u; j < h; ++j) {
                bulk_tr_scale_add(
                    plan, kt,
                    l_mat + static_cast<std::size_t>(g * h + j) * stride,
                    data_shards[ext_nd] + static_cast<std::size_t>(j) * pkt_b,
                    b_c, pkt_b, tmp_a, tmp_b);
            }
        }
    }

    if (plan->is_all_symbol != 0u) {
        /* Group 0 ALSO has non-reserved data slots s = 1+h .. n_g-1!
         * Wait: verify_carbon_part1.py lines 1380-1404!
         * Let's check: L_mat[0][t] (t > 0) = sum_{g>0} L_mat[g][t] + z * sum_j L_mat[t][j].
         * Does L_mat[0][t] depend on Group 0's own non-reserved data slots s = 1+h..9?!
         * Wait: sum_{g=0..h-1} sum_s raw_b[g][s] D[g][s][t] == sum_j A_cols...
         * YES! Let's check verify_carbon_part1.py lines 1386-1404:
         * L_mat[0][t] IS THE TOTAL sum_{s=1..9} raw_b[0][s] D[0][s][t] (INCLUDING globals D[0][1..h][t]
         * AND data D[0][h+1..9][t])! Because in eq (L235), the sum over j gives:
         * sum_{j=0..h-1} A_cols[g][s][j] = raw_b[g][s], so summing all h equations for fixed t gives
         * L_{0,t} + sum_{g>0} L_{g,t} + z * sum_j L_{t,j} == 0 => L_{0,t} = sum_{g>0} L_{g,t} + z * sum_j L_{t,j}!
         * So L_{0,t} is computed purely from g > 0 without touching group 0 data slots directly! */
        for (uint32_t t = 1u; t < h; ++t) {
            uint8_t* l0t = l_mat + static_cast<std::size_t>(t) * stride;
            std::memset(l0t, 0, pkt_b);
            for (uint32_t g = 1u; g < h; ++g) {
                kt.xor_acc(l0t, l_mat + static_cast<std::size_t>(g * h + t) * stride, pkt_b);
            }
            std::memset(s2, 0, pkt_b);
            for (uint32_t j = 0u; j < h; ++j) {
                kt.xor_acc(s2, l_mat + static_cast<std::size_t>(t * h + j) * stride, pkt_b);
            }
            bulk_tr_mul_z_add(plan, kt, l0t, s2, 1u, pkt_b, tmp_a, tmp_b, tmp_c);
        }
        /* L_{0,0} = (sum_{g>0} L_{g,0} + z * sum_{j>0} L_{0,j}) / (1 + z) */
        std::memset(s1, 0, pkt_b);
        for (uint32_t g = 1u; g < h; ++g) {
            kt.xor_acc(s1, l_mat + static_cast<std::size_t>(g * h) * stride, pkt_b);
        }
        std::memset(s2, 0, pkt_b);
        for (uint32_t j = 1u; j < h; ++j) {
            kt.xor_acc(s2, l_mat + static_cast<std::size_t>(j) * stride, pkt_b);
        }
        bulk_tr_mul_z_add(plan, kt, s1, s2, 1u, pkt_b, tmp_a, tmp_b, tmp_c);
        if (plan->base_field_bits == 16u) {
            const Gf64Elem inv1z = gf64_inv(gf64_add(gf64_one(), gf64_z()));
            bulk_gf64_mul_elem(kt, l_mat, s1, inv1z, pkt_b, false);
        } else {
            const Gf256Elem inv1z = gf256_inv(gf256_add(gf256_one(), gf256_z()));
            bulk_gf256_mul_elem(kt, l_mat, s1, inv1z, pkt_b, false, tmp_a, tmp_b);
        }
    }

    /* Finalize globals: P[j][t] = ord_P[j][t] ^ (d_row[j]^{-1} * z * L_mat[t][j]) */
    for (uint32_t j = 0u; j < h; ++j) {
        const uint32_t dj_inv = base_inv_u32(plan->base_field_bits, plan->tr_d_row[j]);
        for (uint32_t t = 0u; t < h; ++t) {
            bulk_tr_mul_z_add(
                plan, kt,
                global_parities[j] + static_cast<std::size_t>(t) * pkt_b,
                l_mat + static_cast<std::size_t>(t * h + j) * stride,
                dj_inv, pkt_b, tmp_a, tmp_b, tmp_c);
        }
    }

    /* Local XOR parities L_g = XOR of all non-zero slots in group g (incl. globals in group 0 for A32/A64) */
    for (uint32_t g = 0u; g < h; ++g) {
        std::memset(local_parities[g], 0, shard_bytes);
        for (uint32_t s = 1u; s < n_g; ++s) {
            const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
            const uint8_t* src = (ext_nd < plan->k)
                ? data_shards[ext_nd]
                : global_parities[ext_nd - (plan->k + plan->l)];
            kt.xor_acc(local_parities[g], src, shard_bytes);
        }
    }
}

/* Exact check of all local + h^2 global equations on D32/A32/D64/A64 */
LynxResult verify_transpose_stripe(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const uint32_t h         = plan->r;
    const uint32_t n_g       = (plan->is_all_symbol != 0u) ? 10u : 9u;
    const std::size_t pkt_b  = shard_bytes / h;
    const std::size_t stride = round_up_64(pkt_b);

    uint8_t* acc_buf = ws;
    uint8_t* rhs_buf = ws + stride;
    uint8_t* tmp_a   = ws + 2u * stride;
    uint8_t* tmp_b   = ws + 3u * stride;
    uint8_t* tmp_c   = ws + 4u * stride;

    /* Check all l local XOR parities (using full shard_bytes at once via kt.xor_acc) */
    uint8_t* loc_buf = ws;
    for (uint32_t g = 0u; g < h; ++g) {
        std::memcpy(loc_buf, all_shards[plan->k + g], shard_bytes);
        for (uint32_t s = 1u; s < n_g; ++s) {
            const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
            kt.xor_acc(loc_buf, all_shards[ext_nd], shard_bytes);
        }
        uint8_t diff = 0u;
        for (std::size_t b = 0u; b < shard_bytes; ++b) {
            diff = static_cast<uint8_t>(diff | loc_buf[b]);
        }
        if (diff != 0u) {
            return LYNX_INTEGRITY_FAILURE;
        }
    }

    /* Check all h^2 global equations */
    for (uint32_t j = 0u; j < h; ++j) {
        for (uint32_t t = 0u; t < h; ++t) {
            std::memset(acc_buf, 0, pkt_b);
            if (plan->is_all_symbol == 0u) {
                bulk_tr_scale_add(
                    plan, kt, acc_buf,
                    all_shards[plan->k + plan->l + j] + static_cast<std::size_t>(t) * pkt_b,
                    plan->tr_d_row[j], pkt_b, tmp_a, tmp_b);
            }
            for (uint32_t g = 0u; g < h; ++g) {
                for (uint32_t s = 1u; s < n_g; ++s) {
                    const uint32_t ac = plan->tr_A_cols[g][s][j];
                    if (ac != 0u) {
                        const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                        bulk_tr_scale_add(
                            plan, kt, acc_buf,
                            all_shards[ext_nd] + static_cast<std::size_t>(t) * pkt_b,
                            ac, pkt_b, tmp_a, tmp_b);
                    }
                }
            }
            std::memset(rhs_buf, 0, pkt_b);
            for (uint32_t s = 1u; s < n_g; ++s) {
                const uint32_t bc = plan->tr_raw_b[t][s];
                if (bc != 0u) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, t, s);
                    bulk_tr_scale_add(
                        plan, kt, rhs_buf,
                        all_shards[ext_nd] + static_cast<std::size_t>(j) * pkt_b,
                        bc, pkt_b, tmp_a, tmp_b);
                }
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
        /* General multi-loss: read all surviving nodes (excluding unused local parities of intact groups) */
        for (uint32_t nd = 0u; nd < plan->n; ++nd) {
            if (is_erased[nd]) {
                continue;
            }
            /* Intact group's local XOR parity is not needed for global equations */
            if (nd >= plan->k && nd < plan->k + plan->l && grp_loss[nd - plan->k] == 0u) {
                continue;
            }
            for (uint32_t p = 0u; p < h; ++p) {
                out_rp->helper_mask[nd * h + p] = 1u;
            }
        }
        out_rp->is_fast_schedule = 0u;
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

LynxResult repair_transpose_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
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
            /* Single standalone global parity P_j on D32/D64: compute via full transpose encode into scratch */
            const uint8_t* d_ptrs[64];
            uint8_t* tmp_loc[8];
            uint8_t* tmp_glob[8];
            /* Check contiguous helper packets -> stage data_shards if needed, or copy pkt-by-pkt */
            uint8_t* stage_d = ws;
            uint8_t* stage_l = stage_d + static_cast<std::size_t>(plan->k) * round_up_64(shard_bytes);
            uint8_t* stage_g = stage_l + static_cast<std::size_t>(plan->l) * round_up_64(shard_bytes);
            uint8_t* enc_ws  = stage_g + static_cast<std::size_t>(plan->r) * round_up_64(shard_bytes);
            for (uint32_t d = 0u; d < plan->k; ++d) {
                uint8_t* dst_d = stage_d + static_cast<std::size_t>(d) * round_up_64(shard_bytes);
                for (uint32_t p = 0u; p < h; ++p) {
                    std::memcpy(dst_d + static_cast<std::size_t>(p) * pkt_b, helper_packets[d * h + p], pkt_b);
                }
                d_ptrs[d] = dst_d;
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                tmp_loc[g] = stage_l + static_cast<std::size_t>(g) * round_up_64(shard_bytes);
            }
            for (uint32_t j = 0u; j < plan->r; ++j) {
                tmp_glob[j] = stage_g + static_cast<std::size_t>(j) * round_up_64(shard_bytes);
            }
            encode_transpose_stripe(plan, kt, d_ptrs, tmp_loc, tmp_glob, shard_bytes, enc_ws);
            const uint32_t j_idx = rp.erased_nodes[0] - (plan->k + plan->l);
            std::memcpy(out_recovered[0], tmp_glob[j_idx], shard_bytes);
            return LYNX_SUCCESS;
        }
        /* Pure local XOR peeling for singleton-loss groups */
        for (uint32_t i = 0u; i < rp.erased_count; ++i) {
            const uint32_t nd = rp.erased_nodes[i];
            const uint32_t g  = node_group_of(plan, nd);
            for (uint32_t p = 0u; p < h; ++p) {
                uint8_t* dst_p = out_recovered[i] + static_cast<std::size_t>(p) * pkt_b;
                std::memset(dst_p, 0, pkt_b);
                for (uint32_t s = 0u; s < n_g; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    if (ext_nd == nd) {
                        continue;
                    }
                    kt.xor_acc(dst_p, helper_packets[ext_nd * h + p], pkt_b);
                }
            }
        }
        return LYNX_SUCCESS;
    }

    if (mode == 2u) {
        /* Exact 14.00S / 14.75S / 15.00S / 15.875S None-poisoned same-group pair repair! */
        uint32_t out_a_idx = 0u, out_b_idx = 1u;
        if (node_local_slot_of(plan, rp.erased_nodes[0]) != sa) {
            out_a_idx = 1u;
            out_b_idx = 0u;
        }
        uint8_t* loc_ab = ws;
        uint8_t* r_vec  = loc_ab + static_cast<std::size_t>(h) * stride;
        uint8_t* sub_z  = r_vec + static_cast<std::size_t>(h) * stride;
        uint8_t* num    = sub_z + stride;
        uint8_t* tmp_a  = num + stride;
        uint8_t* tmp_b  = tmp_a + stride;
        uint8_t* tmp_c  = tmp_b + stride;

        /* 1. Compute loc_ab[p] = XOR_{s != a, b} D[tg][s][p] */
        for (uint32_t p = 0u; p < h; ++p) {
            uint8_t* lp = loc_ab + static_cast<std::size_t>(p) * stride;
            std::memset(lp, 0, pkt_b);
            for (uint32_t s = 0u; s < n_g; ++s) {
                if (s == sa || s == sb) {
                    continue;
                }
                const uint32_t ext_nd = group_slot_to_ext(plan, tg, s);
                kt.xor_acc(lp, helper_packets[ext_nd * h + p], pkt_b);
            }
        }

        /* 2. Compute R_vec[j] for j = 0..h-1 */
        for (uint32_t j = 0u; j < h; ++j) {
            uint8_t* rv = r_vec + static_cast<std::size_t>(j) * stride;
            std::memset(rv, 0, pkt_b);
            if (plan->is_all_symbol == 0u) {
                const uint32_t ext_g = plan->k + plan->l + j;
                bulk_tr_scale_add(plan, kt, rv, helper_packets[ext_g * h + tg], plan->tr_d_row[j], pkt_b, tmp_a, tmp_b);
            }
            for (uint32_t og = 0u; og < h; ++og) {
                for (uint32_t s = 1u; s < n_g; ++s) {
                    if (og == tg && (s == sa || s == sb)) {
                        continue;
                    }
                    const uint32_t ac = plan->tr_A_cols[og][s][j];
                    if (ac != 0u) {
                        const uint32_t ext_nd = group_slot_to_ext(plan, og, s);
                        bulk_tr_scale_add(plan, kt, rv, helper_packets[ext_nd * h + tg], ac, pkt_b, tmp_a, tmp_b);
                    }
                }
            }
            /* Add z * sum_{s != a, b} raw_b[tg][s] * D[tg][s][j] */
            std::memset(sub_z, 0, pkt_b);
            for (uint32_t s = 1u; s < n_g; ++s) {
                if (s == sa || s == sb) {
                    continue;
                }
                const uint32_t bc = plan->tr_raw_b[tg][s];
                if (bc != 0u) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, tg, s);
                    bulk_tr_scale_add(plan, kt, sub_z, helper_packets[ext_nd * h + j], bc, pkt_b, tmp_a, tmp_b);
                }
            }
            bulk_tr_mul_z_add(plan, kt, rv, sub_z, 1u, pkt_b, tmp_a, tmp_b, tmp_c);
            /* Add A[tg][sb][j] * loc_ab[tg] + z * raw_b[tg][sb] * loc_ab[j] */
            if (plan->tr_A_cols[tg][sb][j] != 0u) {
                bulk_tr_scale_add(
                    plan, kt, rv,
                    loc_ab + static_cast<std::size_t>(tg) * stride,
                    plan->tr_A_cols[tg][sb][j], pkt_b, tmp_a, tmp_b);
            }
            if (plan->tr_raw_b[tg][sb] != 0u) {
                bulk_tr_mul_z_add(
                    plan, kt, rv,
                    loc_ab + static_cast<std::size_t>(j) * stride,
                    plan->tr_raw_b[tg][sb], pkt_b, tmp_a, tmp_b, tmp_c);
            }
        }

        /* 3. Solve diagonal j == tg, then off-diagonal j != tg */
        const uint32_t da_tg = plan->tr_A_cols[tg][sa][tg] ^ plan->tr_A_cols[tg][sb][tg];
        const uint32_t db    = plan->tr_raw_b[tg][sa] ^ plan->tr_raw_b[tg][sb];
        if (db == 0u) {
            return LYNX_UNCORRECTABLE;
        }
        uint8_t* u_tg_dst = out_recovered[out_a_idx] + static_cast<std::size_t>(tg) * pkt_b;
        uint8_t* b_tg_dst = out_recovered[out_b_idx] + static_cast<std::size_t>(tg) * pkt_b;

        if (plan->base_field_bits == 16u) {
            const Gf64Elem denom = gf64_add(
                gf64_scale_b(static_cast<uint16_t>(da_tg), gf64_one()),
                gf64_scale_b(static_cast<uint16_t>(db), gf64_z()));
            const Gf64Elem inv_denom = gf64_inv(denom);
            bulk_gf64_mul_elem(kt, u_tg_dst, r_vec + static_cast<std::size_t>(tg) * stride, inv_denom, pkt_b, false);
            std::memcpy(b_tg_dst, loc_ab + static_cast<std::size_t>(tg) * stride, pkt_b);
            kt.xor_acc(b_tg_dst, u_tg_dst, pkt_b);

            const Gf64Elem z_db_inv = gf64_inv(gf64_scale_b(static_cast<uint16_t>(db), gf64_z()));
            for (uint32_t j = 0u; j < h; ++j) {
                if (j == tg) {
                    continue;
                }
                const uint32_t da_j = plan->tr_A_cols[tg][sa][j] ^ plan->tr_A_cols[tg][sb][j];
                std::memcpy(num, r_vec + static_cast<std::size_t>(j) * stride, pkt_b);
                if (da_j != 0u) {
                    bulk_gf64_scale_b_add(kt, num, u_tg_dst, static_cast<uint16_t>(da_j), pkt_b);
                }
                uint8_t* u_j_dst = out_recovered[out_a_idx] + static_cast<std::size_t>(j) * pkt_b;
                uint8_t* b_j_dst = out_recovered[out_b_idx] + static_cast<std::size_t>(j) * pkt_b;
                bulk_gf64_mul_elem(kt, u_j_dst, num, z_db_inv, pkt_b, false);
                std::memcpy(b_j_dst, loc_ab + static_cast<std::size_t>(j) * stride, pkt_b);
                kt.xor_acc(b_j_dst, u_j_dst, pkt_b);
            }
        } else {
            const Gf256Elem denom = gf256_add(
                gf256_scale_b(da_tg, gf256_one()),
                gf256_scale_b(db, gf256_z()));
            const Gf256Elem inv_denom = gf256_inv(denom);
            bulk_gf256_mul_elem(kt, u_tg_dst, r_vec + static_cast<std::size_t>(tg) * stride, inv_denom, pkt_b, false, tmp_a, tmp_b);
            std::memcpy(b_tg_dst, loc_ab + static_cast<std::size_t>(tg) * stride, pkt_b);
            kt.xor_acc(b_tg_dst, u_tg_dst, pkt_b);

            const Gf256Elem z_db_inv = gf256_inv(gf256_scale_b(db, gf256_z()));
            for (uint32_t j = 0u; j < h; ++j) {
                if (j == tg) {
                    continue;
                }
                const uint32_t da_j = plan->tr_A_cols[tg][sa][j] ^ plan->tr_A_cols[tg][sb][j];
                std::memcpy(num, r_vec + static_cast<std::size_t>(j) * stride, pkt_b);
                if (da_j != 0u) {
                    bulk_gf256_scale_b_add(kt, num, u_tg_dst, da_j, pkt_b, tmp_a, tmp_b);
                }
                uint8_t* u_j_dst = out_recovered[out_a_idx] + static_cast<std::size_t>(j) * pkt_b;
                uint8_t* b_j_dst = out_recovered[out_b_idx] + static_cast<std::size_t>(j) * pkt_b;
                bulk_gf256_mul_elem(kt, u_j_dst, num, z_db_inv, pkt_b, false, tmp_a, tmp_b);
                std::memcpy(b_j_dst, loc_ab + static_cast<std::size_t>(j) * stride, pkt_b);
                kt.xor_acc(b_j_dst, u_j_dst, pkt_b);
            }
        }
        return LYNX_SUCCESS;
    }

    /* Mode 3: General multi-loss transpose solver (peel singletons, then solve u*h <= h^2 system over E) */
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

    /* Track available packet pointers (initially surviving helpers; peeled singletons get added) */
    const uint8_t* avail_pkt[80][8];
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        for (uint32_t p = 0u; p < h; ++p) {
            avail_pkt[nd][p] = is_erased[nd] ? nullptr : helper_packets[nd * h + p];
        }
    }

    /* 1. Peel any singleton-loss groups directly into out_recovered */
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
                std::memset(dst_p, 0, pkt_b);
                for (uint32_t s = 0u; s < n_g; ++s) {
                    if (s == lost_s) {
                        continue;
                    }
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    kt.xor_acc(dst_p, avail_pkt[ext_nd][p], pkt_b);
                }
                avail_pkt[lost_ext][p] = dst_p;
            }
            is_erased[lost_ext] = false;
            grp_loss_cnt[g]     = 0u;
        }
    }

    /* 2. Assign unknowns for remaining multi-loss groups (pivot = first erased slot; non-pivots = unknowns)
     *    + any erased standalone globals (for D32/D64). */
    struct UnkNode {
        bool     is_global;
        uint32_t g;
        uint32_t slot;
        uint32_t piv_slot;
        uint32_t ext_nd;
    };
    UnkNode unk_nodes[8];
    uint32_t num_unk_nodes = 0u;
    uint32_t grp_piv_slot[8];
    for (uint32_t g = 0u; g < h; ++g) {
        grp_piv_slot[g] = 255u;
        if (grp_loss_cnt[g] >= 2u) {
            grp_piv_slot[g] = grp_loss_slots[g][0];
            for (uint32_t i = 1u; i < grp_loss_cnt[g]; ++i) {
                const uint32_t s = grp_loss_slots[g][i];
                unk_nodes[num_unk_nodes++] = {false, g, s, grp_piv_slot[g], group_slot_to_ext(plan, g, s)};
            }
        }
    }
    if (plan->is_all_symbol == 0u) {
        for (uint32_t j = 0u; j < h; ++j) {
            const uint32_t ext_g = plan->k + plan->l + j;
            if (is_erased[ext_g]) {
                unk_nodes[num_unk_nodes++] = {true, h, j, 0u, ext_g};
            }
        }
    }
    const uint32_t m_unk = num_unk_nodes * h;
    const uint32_t n_eq  = h * h;
    if (m_unk == 0u) {
        return LYNX_SUCCESS;
    }

    /* Workspace layout for Mode 3:
     *   loc_surv[h * h] : h*h * stride (survivor XOR sum per multi-loss group g, packet p)
     *   rhs_all[n_eq]   : n_eq * stride
     *   sub_z, tmp_a, tmp_b, tmp_c : 4 * stride
     *   matrix area (for GF256 64x64): 3 * 64 * 64 * sizeof(Gf256Elem) = 393,216 B */
    uint8_t* loc_surv = ws;
    uint8_t* rhs_all  = loc_surv + static_cast<std::size_t>(h * h) * stride;
    uint8_t* sub_z    = rhs_all + static_cast<std::size_t>(n_eq) * stride;
    uint8_t* tmp_a    = sub_z + stride;
    uint8_t* tmp_b    = tmp_a + stride;
    uint8_t* tmp_c    = tmp_b + stride;
    uint8_t* mat_area = tmp_c + stride;

    /* Compute survivor XOR sum loc_surv[g][p] for every multi-loss group */
    for (uint32_t g = 0u; g < h; ++g) {
        if (grp_piv_slot[g] == 255u) {
            continue;
        }
        for (uint32_t p = 0u; p < h; ++p) {
            uint8_t* lp = loc_surv + static_cast<std::size_t>(g * h + p) * stride;
            std::memset(lp, 0, pkt_b);
            for (uint32_t s = 0u; s < n_g; ++s) {
                const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                if (!is_erased[ext_nd]) {
                    kt.xor_acc(lp, avail_pkt[ext_nd][p], pkt_b);
                }
            }
        }
    }

    /* Compute RHS for all n_eq = h^2 equations (j, t):
     * Equation (j, t):
     *   [!is_all_sym] d_row[j]*P[j][t] + sum_{g,s} A[g][s][j]*D[g][s][t] + z * sum_s b[t][s]*D[t][s][j] == 0
     * Substitute D[g][piv][p] = loc_surv[g][p] ^ XOR_{u in g} D[g][s_u][p]. */
    for (uint32_t j = 0u; j < h; ++j) {
        for (uint32_t t = 0u; t < h; ++t) {
            uint8_t* rv = rhs_all + static_cast<std::size_t>(j * h + t) * stride;
            std::memset(rv, 0, pkt_b);
            if (plan->is_all_symbol == 0u) {
                const uint32_t ext_g = plan->k + plan->l + j;
                if (!is_erased[ext_g]) {
                    bulk_tr_scale_add(plan, kt, rv, avail_pkt[ext_g][t], plan->tr_d_row[j], pkt_b, tmp_a, tmp_b);
                }
            }
            for (uint32_t g = 0u; g < h; ++g) {
                for (uint32_t s = 1u; s < n_g; ++s) {
                    const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
                    if (!is_erased[ext_nd]) {
                        const uint32_t ac = plan->tr_A_cols[g][s][j];
                        if (ac != 0u) {
                            bulk_tr_scale_add(plan, kt, rv, avail_pkt[ext_nd][t], ac, pkt_b, tmp_a, tmp_b);
                        }
                    }
                }
                if (grp_piv_slot[g] != 255u) {
                    const uint32_t acp = plan->tr_A_cols[g][grp_piv_slot[g]][j];
                    if (acp != 0u) {
                        bulk_tr_scale_add(
                            plan, kt, rv,
                            loc_surv + static_cast<std::size_t>(g * h + t) * stride,
                            acp, pkt_b, tmp_a, tmp_b);
                    }
                }
            }
            std::memset(sub_z, 0, pkt_b);
            for (uint32_t s = 1u; s < n_g; ++s) {
                const uint32_t ext_nd = group_slot_to_ext(plan, t, s);
                if (!is_erased[ext_nd]) {
                    const uint32_t bc = plan->tr_raw_b[t][s];
                    if (bc != 0u) {
                        bulk_tr_scale_add(plan, kt, sub_z, avail_pkt[ext_nd][j], bc, pkt_b, tmp_a, tmp_b);
                    }
                }
            }
            if (grp_piv_slot[t] != 255u) {
                const uint32_t bcp = plan->tr_raw_b[t][grp_piv_slot[t]];
                if (bcp != 0u) {
                    bulk_tr_scale_add(
                        plan, kt, sub_z,
                        loc_surv + static_cast<std::size_t>(t * h + j) * stride,
                        bcp, pkt_b, tmp_a, tmp_b);
                }
            }
            bulk_tr_mul_z_add(plan, kt, rv, sub_z, 1u, pkt_b, tmp_a, tmp_b, tmp_c);
        }
    }

    /* Build n_eq x m_unk matrix over E, select m_unk independent rows, invert, and apply to RHS */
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
                    const UnkNode& un = unk_nodes[ui];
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
                    m_work[r * m_unk + c] = gf64_add(m_work[r * m_unk + c], gf64_mul(f, m_work[cur_r * m_unk + c]));
                }
            }
            sel_rows[cur_r] = row_id[cur_r];
            ++cur_r;
        }
        for (uint32_t r = 0u; r < m_unk; ++r) {
            std::memcpy(&m_sq[r * m_unk], &m_full[sel_rows[r] * m_unk], static_cast<std::size_t>(m_unk) * sizeof(Gf64Elem));
        }
        if (!mat_inv_gf64(m_sq, m_inv, m_unk)) {
            return LYNX_UNCORRECTABLE;
        }
        for (uint32_t ui = 0u; ui < num_unk_nodes; ++ui) {
            const uint32_t oi = out_idx_of[unk_nodes[ui].ext_nd];
            for (uint32_t p = 0u; p < h; ++p) {
                const uint32_t unk_i = ui * h + p;
                uint8_t* dst_p = out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b;
                std::memset(dst_p, 0, pkt_b);
                for (uint32_t r = 0u; r < m_unk; ++r) {
                    const Gf64Elem coeff = m_inv[unk_i * m_unk + r];
                    if (!gf64_is_zero(coeff)) {
                        bulk_gf64_mul_elem(
                            kt, dst_p,
                            rhs_all + static_cast<std::size_t>(sel_rows[r]) * stride,
                            coeff, pkt_b, true);
                    }
                }
                avail_pkt[unk_nodes[ui].ext_nd][p] = dst_p;
            }
        }
    } else {
        /* GF(2^256) matrix arrays live in caller workspace `mat_area` (0 stack bloat!) */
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
                    const UnkNode& un = unk_nodes[ui];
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
        if (!mat_inv_gf256(m_work, m_inv, m_unk)) {
            return LYNX_UNCORRECTABLE;
        }
        for (uint32_t ui = 0u; ui < num_unk_nodes; ++ui) {
            const uint32_t oi = out_idx_of[unk_nodes[ui].ext_nd];
            for (uint32_t p = 0u; p < h; ++p) {
                const uint32_t unk_i = ui * h + p;
                uint8_t* dst_p = out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b;
                std::memset(dst_p, 0, pkt_b);
                for (uint32_t r = 0u; r < m_unk; ++r) {
                    const Gf256Elem coeff = m_inv[unk_i * m_unk + r];
                    if (!gf256_is_zero(coeff)) {
                        bulk_gf256_mul_elem(
                            kt, dst_p,
                            rhs_all + static_cast<std::size_t>(sel_rows[r]) * stride,
                            coeff, pkt_b, true, tmp_a, tmp_b);
                    }
                }
                avail_pkt[unk_nodes[ui].ext_nd][p] = dst_p;
            }
        }
    }

    /* 3. Recover each multi-loss group's pivot node via local XOR */
    for (uint32_t g = 0u; g < h; ++g) {
        if (grp_piv_slot[g] == 255u) {
            continue;
        }
        const uint32_t piv_ext = group_slot_to_ext(plan, g, grp_piv_slot[g]);
        const uint32_t oi      = out_idx_of[piv_ext];
        for (uint32_t p = 0u; p < h; ++p) {
            uint8_t* dst_p = out_recovered[oi] + static_cast<std::size_t>(p) * pkt_b;
            std::memcpy(dst_p, loc_surv + static_cast<std::size_t>(g * h + p) * stride, pkt_b);
            for (uint32_t i = 1u; i < grp_loss_cnt[g]; ++i) {
                const uint32_t nonpiv_ext = group_slot_to_ext(plan, g, grp_loss_slots[g][i]);
                kt.xor_acc(dst_p, avail_pkt[nonpiv_ext][p], pkt_b);
            }
        }
    }
    return LYNX_SUCCESS;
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

    /* 1. Peel singleton-loss groups */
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
            std::memset(dst, 0, shard_bytes);
            for (uint32_t s = 0u; s < 9u; ++s) {
                if (s == lost_s) {
                    continue;
                }
                kt.xor_acc(dst, avail[group_slot_to_ext(plan, g, s)], shard_bytes);
            }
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

    const std::size_t stride = round_up_64(shard_bytes);
    uint8_t* loc_surv = ws;
    uint8_t* glob_rhs = loc_surv + 4u * stride;

    /* Compute survivor XOR for every multi-loss group */
    for (uint32_t g = 0u; g < 4u; ++g) {
        if (grp_loss_cnt[g] < 2u) {
            continue;
        }
        uint8_t* lp = loc_surv + static_cast<std::size_t>(g) * stride;
        std::memset(lp, 0, shard_bytes);
        for (uint32_t s = 0u; s < 9u; ++s) {
            const uint32_t ext_nd = group_slot_to_ext(plan, g, s);
            if (!is_erased[ext_nd]) {
                kt.xor_acc(lp, avail[ext_nd], shard_bytes);
            }
        }
    }

    /* Compute all 4 global parity RHS vectors via kt.gf16_matvec */
    uint16_t rhs_mat[4 * 40];
    const uint8_t* rhs_in[40];
    uint32_t rhs_cols = 0u;
    for (uint32_t d = 0u; d < 32u; ++d) {
        if (!is_erased[d]) {
            rhs_in[rhs_cols] = avail[d];
            for (uint32_t j = 0u; j < 4u; ++j) {
                rhs_mat[j * 40u + rhs_cols] = plan->c16[j][d];
            }
            ++rhs_cols;
        }
    }
    for (uint32_t g = 0u; g < 4u; ++g) {
        if (grp_loss_cnt[g] >= 2u) {
            const uint32_t piv_s = grp_loss_slots[g][0];
            if (piv_s >= 1u) {
                const uint32_t piv_d = 8u * g + (piv_s - 1u);
                rhs_in[rhs_cols] = loc_surv + static_cast<std::size_t>(g) * stride;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    rhs_mat[j * 40u + rhs_cols] = plan->c16[j][piv_d];
                }
                ++rhs_cols;
            }
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (!is_erased[36u + j]) {
            rhs_in[rhs_cols] = avail[36u + j];
            for (uint32_t r = 0u; r < 4u; ++r) {
                rhs_mat[r * 40u + rhs_cols] = (r == j) ? 1u : 0u;
            }
            ++rhs_cols;
        }
    }
    /* Repack rhs_mat tightly to stride rhs_cols */
    uint16_t rhs_mat_packed[4 * 40];
    for (uint32_t j = 0u; j < 4u; ++j) {
        std::memcpy(&rhs_mat_packed[j * rhs_cols], &rhs_mat[j * 40u], static_cast<std::size_t>(rhs_cols) * sizeof(uint16_t));
    }
    uint8_t* rhs_out[4] = {
        glob_rhs + 0u * stride,
        glob_rhs + 1u * stride,
        glob_rhs + 2u * stride,
        glob_rhs + 3u * stride
    };
    if (rhs_cols > 0u) {
        kt.gf16_matvec(rhs_mat_packed, 4u, rhs_cols, rhs_in, rhs_out, shard_bytes, false);
    } else {
        for (uint32_t j = 0u; j < 4u; ++j) {
            std::memset(rhs_out[j], 0, shard_bytes);
        }
    }

    /* Obtain 4x4 row-chord inverse (either from orbit table with C_j transport OR direct Gauss-Jordan!) */
    uint16_t row_inv[4][4];
    uint32_t unk_row_in_padded[4];

    /* Pad mask40 to cost 4 with surviving globals if num_unk < 4 */
    uint64_t padded_mask = mask40;
    uint32_t padded_cnt  = num_unk;
    for (uint32_t j = 0u; j < 4u && padded_cnt < 4u; ++j) {
        if (((padded_mask >> (36u + j)) & 1u) == 0u) {
            padded_mask |= (uint64_t(1u) << (36u + j));
            ++padded_cnt;
        }
    }

    /* Map each real unknown to its exact row index in canonical padded_mask ordering */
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

    if (table != nullptr) {
        const LynxResult lr = frob16_orbit_lookup_inverse(table, padded_mask, row_inv, nullptr, nullptr);
        if (lr != LYNX_SUCCESS) {
            return lr;
        }
    } else {
        uint16_t chart[4][9][4];
        std::memset(chart, 0, sizeof(chart));
        for (uint32_t g = 0u; g < 4u; ++g) {
            for (uint32_t s = 1u; s < 9u; ++s) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    chart[g][s][j] = plan->c16[j][8u * g + (s - 1u)];
                }
            }
        }
        uint16_t mat16[16];
        uint16_t inv16[16];
        build_chord_mat_from_mask(chart, padded_mask, mat16);
        if (!mat_inv_gf16(mat16, inv16, 4u)) {
            return LYNX_UNCORRECTABLE;
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                row_inv[r][c] = inv16[r * 4u + c];
            }
        }
    }

    /* Apply transpose of row_inv: unk[u] = sum_{k=0..3} row_inv[k][unk_row_in_padded[u]] * rhs[k] */
    uint16_t solve_mat[4 * 4];
    uint8_t* solve_out[4];
    const uint8_t* rhs_in4[4] = {rhs_out[0], rhs_out[1], rhs_out[2], rhs_out[3]};
    for (uint32_t u = 0u; u < num_unk; ++u) {
        const uint32_t col_in_inv = unk_row_in_padded[u];
        for (uint32_t k = 0u; k < 4u; ++k) {
            solve_mat[u * 4u + k] = row_inv[k][col_in_inv];
        }
        solve_out[u] = out_recovered[out_idx_of[unk_ext[u]]];
    }
    kt.gf16_matvec(solve_mat, num_unk, 4u, rhs_in4, solve_out, shard_bytes, false);

    for (uint32_t u = 0u; u < num_unk; ++u) {
        avail[unk_ext[u]] = solve_out[u];
    }

    /* 3. Recover each multi-loss group's pivot via local XOR */
    for (uint32_t g = 0u; g < 4u; ++g) {
        if (grp_loss_cnt[g] < 2u) {
            continue;
        }
        const uint32_t piv_ext = group_slot_to_ext(plan, g, grp_loss_slots[g][0]);
        uint8_t* dst = out_recovered[out_idx_of[piv_ext]];
        std::memcpy(dst, loc_surv + static_cast<std::size_t>(g) * stride, shard_bytes);
        for (uint32_t i = 1u; i < grp_loss_cnt[g]; ++i) {
            const uint32_t nonpiv_ext = group_slot_to_ext(plan, g, grp_loss_slots[g][i]);
            kt.xor_acc(dst, avail[nonpiv_ext], shard_bytes);
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

/* ========================================================================== */
/* Public / Internal Exported Challenger Functions                            */
/* ========================================================================== */

void build_frob16_chart(Frob16SeedKind seed_kind, uint16_t out_chart[4][9][4]) noexcept {
    static const uint16_t kU0[4] = {13u, 81u, 177u, 236u};
    if (seed_kind == FROB16_SEED_KUMMER_VK) {
        static const uint32_t kJ[9] = {0u, 210u, 19u, 47u, 238u, 144u, 248u, 113u, 9u};
        const uint16_t zeta = gf16_pow_s(300u, 255u);
        uint16_t v0[9];
        for (uint32_t s = 0u; s < 9u; ++s) {
            v0[s] = gf16_mul_s(12u, gf16_pow_s(zeta, kJ[s]));
        }
        make_cauchy_frob16(v0, kU0, out_chart);
        return;
    }
    if (seed_kind == FROB16_SEED_RATIONAL_V0) {
        static const uint16_t kV0[9] = {
            12u, 30881u, 10718u, 30937u, 10743u, 57468u, 57380u, 57500u, 57540u
        };
        make_cauchy_frob16(kV0, kU0, out_chart);
        return;
    }
    build_es01_chart(out_chart);
}

LynxResult init_challenger_plan(
    LrcArenaVariant variant,
    Frob16SeedKind  frob16_seed,
    LrcPlan*        plan) noexcept {
    switch (variant) {
        case LRC_VAR_ARENA_AS_PACK4_LW:
            init_as_pack4_plan(plan, false);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_AS_PACK4_RF:
            init_as_pack4_plan(plan, true);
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
    std::size_t           /* ws_bytes */) noexcept {
    switch (plan->variant) {
        case LRC_VAR_ARENA_AS_PACK4_LW:
            encode_as_pack4_lw_fast(plan, kt, data_shards, local_parities, global_parities, shard_bytes, ws);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_AS_PACK4_RF:
            encode_as_pack4_rf_matvec(plan, kt, data_shards, local_parities, global_parities, shard_bytes);
            return LYNX_SUCCESS;
        case LRC_VAR_ARENA_FROB16_ONDEMAND:
        case LRC_VAR_ARENA_FROB16_ORBIT_SORTED: {
            for (uint32_t g = 0u; g < 4u; ++g) {
                std::memcpy(local_parities[g], data_shards[8u * g], shard_bytes);
                for (uint32_t s = 1u; s < 8u; ++s) {
                    kt.xor_acc(local_parities[g], data_shards[8u * g + s], shard_bytes);
                }
            }
            uint16_t mat[4 * 32];
            for (uint32_t j = 0u; j < 4u; ++j) {
                std::memcpy(&mat[j * 32u], plan->c16[j], 32u * sizeof(uint16_t));
            }
            kt.gf16_matvec(mat, 4u, 32u, data_shards, global_parities, shard_bytes, false);
            return LYNX_SUCCESS;
        }
        case LRC_VAR_ARENA_D32_TRANSPOSE:
        case LRC_VAR_ARENA_A32_TRANSPOSE:
        case LRC_VAR_ARENA_D64_TRANSPOSE:
        case LRC_VAR_ARENA_A64_TRANSPOSE:
            encode_transpose_stripe(plan, kt, data_shards, local_parities, global_parities, shard_bytes, ws);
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
    std::size_t           /* ws_bytes */) noexcept {
    switch (plan->variant) {
        case LRC_VAR_ARENA_AS_PACK4_LW:
        case LRC_VAR_ARENA_AS_PACK4_RF:
            return repair_as4_subpackets(plan, kt, rp, helper_packets, out_recovered, shard_bytes);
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
            return repair_transpose_subpackets(plan, kt, rp, helper_packets, out_recovered, shard_bytes, ws);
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
