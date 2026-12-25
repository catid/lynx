// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Diagonal MDS coordinates (LYNX_LAYOUT_DIAGONAL_MDS = 9) on existing Profile 230
// (LYNX_PROFILE_TRANSPOSE_FLAT_T16, 64+16):
//   - Physical 4 KiB sector layout: pi_{a,g}(t, u) = (t ^ g)*L + ((u + floor(a*L/5)) mod L)
//   - Preserves 100% identical Flat-T16 V[16][80] + gamma*(U X)^T = 0 parity-check algebra
//   - Preserves 8.6875 S (139/16) single-disk repair with 1 contiguous physical extent/helper
//   - Recovers any common-range burst up to floor(N/5) sectors (51/256 = 19.92% at 1 MiB/disk)
//     and any arbitrary sector mask touching <= 16 diagonal coordinates per lane u across all 80 disks.
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC, 0 heap allocations).

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "diagonal_mds_t16.hpp"

#include <limits.h>
#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

namespace {

constexpr size_t align64_const(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

constexpr uint32_t pair_idx16(uint32_t p, uint32_t t) noexcept {
    return (t * (t - 1u)) / 2u + p;
}

bool mask_bit(const lynx_mask_t& m, uint32_t bit) noexcept {
    return ((m.words[bit >> 6u] >> (bit & 63u)) & UINT64_C(1)) != 0u;
}

uint8_t* start_pod_u8(void* p, size_t n) noexcept {
    return (n == 0u) ? static_cast<uint8_t*>(p) : static_cast<uint8_t*>(memmove(p, p, n));
}

const uint8_t** start_pod_cptr(void* p, size_t n) noexcept {
    return (n == 0u)
               ? static_cast<const uint8_t**>(p)
               : static_cast<const uint8_t**>(memmove(p, p, n * sizeof(const uint8_t*)));
}

uint8_t** start_pod_ptr(void* p, size_t n) noexcept {
    return (n == 0u)
               ? static_cast<uint8_t**>(p)
               : static_cast<uint8_t**>(memmove(p, p, n * sizeof(uint8_t*)));
}

size_t* start_pod_sz(void* p, size_t n) noexcept {
    return (n == 0u)
               ? static_cast<size_t*>(p)
               : static_cast<size_t*>(memmove(p, p, n * sizeof(size_t)));
}

lynx_range_t* start_pod_range(void* p, size_t n) noexcept {
    return (n == 0u)
               ? static_cast<lynx_range_t*>(p)
               : static_cast<lynx_range_t*>(memmove(p, p, n * sizeof(lynx_range_t)));
}

T16DiagLanePlan* start_pod_lanes(void* p, size_t n) noexcept {
    return (n == 0u)
               ? static_cast<T16DiagLanePlan*>(p)
               : static_cast<T16DiagLanePlan*>(memmove(p, p, n * sizeof(T16DiagLanePlan)));
}

const T16DiagLanePlan* get_const_lanes(const T16DiagPreparedBurstPlan* prep) noexcept {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(prep);
    return reinterpret_cast<const T16DiagLanePlan*>(base + align64_const(sizeof(T16DiagPreparedBurstPlan)));
}

T16DiagLanePlan* get_mut_lanes(T16DiagPreparedBurstPlan* prep, uint32_t num_lanes) noexcept {
    uint8_t* base = reinterpret_cast<uint8_t*>(prep);
    return start_pod_lanes(base + align64_const(sizeof(T16DiagPreparedBurstPlan)), num_lanes);
}

inline uint32_t ext_bank(uint32_t ext_node) noexcept {
    return (ext_node < kT16K) ? (1u + (ext_node >> 4u)) : 0u;
}

inline uint32_t ext_grp(uint32_t ext_node) noexcept {
    return (ext_node < kT16K) ? (ext_node & 15u) : (ext_node - kT16K);
}

inline uint32_t bank_grp_to_ext(uint32_t a, uint32_t g) noexcept {
    return (a == 0u) ? (kT16K + g) : (((a - 1u) << 4u) | g);
}

LynxResult check_diag_subpacket_bytes(size_t subpacket_bytes) noexcept {
    if (subpacket_bytes < kT16DiagSectorBytes || (subpacket_bytes % kT16DiagSectorBytes) != 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (subpacket_bytes > (SIZE_MAX / kT16Alpha)) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

void diag_run_cauchy145(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const              data_in[kT16K],
    uint8_t* const                    y_out[kT16R],
    uint8_t* const                    dxor_out[kT16R],
    bool                              xor_diag_into_y,
    size_t                            bytes) noexcept {
    if (kt.t16_cauchy145 != nullptr) {
        kt.t16_cauchy145(data_in, y_out, dxor_out, xor_diag_into_y, bytes);
        return;
    }
    if (dxor_out != nullptr) {
        for (uint32_t g = 0u; g < kT16R; ++g) {
            const uint8_t* s4[4] = {
                data_in[g],
                data_in[g + 16u],
                data_in[g + 32u],
                data_in[g + 48u]
            };
            kt.xor_multi_region(dxor_out[g], s4, 4u, bytes, false);
        }
    }
    uint8_t v_mat[kT16R * kT16K];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        for (uint32_t d = 0u; d < kT16K; ++d) {
            uint8_t v = plan.V[p][kT16R + d];
            if (xor_diag_into_y && (d & 15u) == p) {
                v = static_cast<uint8_t>(v ^ 1u);
            }
            v_mat[p * kT16K + d] = v;
        }
    }
    kt.gf8_matvec(v_mat, kT16R, kT16K, data_in, y_out, bytes, false);
}

// Gauss-Jordan n x n matrix inverse over GF(2^8) (0x11D).
// `work` requires 2 * n * n bytes (`mat_in` is n x n, `inv_out` is n x n).
bool diag_gf8_mat_inv(
    const uint8_t* mat_in,
    uint8_t*       inv_out,
    uint32_t       n,
    uint8_t*       work) noexcept {
    if (n == 0u) {
        return true;
    }
    const size_t wcols = static_cast<size_t>(2u * n);
    memset(work, 0, static_cast<size_t>(n) * wcols);
    for (uint32_t r = 0u; r < n; ++r) {
        memcpy(work + static_cast<size_t>(r) * wcols,
               mat_in + static_cast<size_t>(r) * n,
               n);
        work[static_cast<size_t>(r) * wcols + n + r] = 1u;
    }
    for (uint32_t col = 0u; col < n; ++col) {
        uint32_t piv = n;
        for (uint32_t r = col; r < n; ++r) {
            if (work[static_cast<size_t>(r) * wcols + col] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            uint8_t* row_c = work + static_cast<size_t>(col) * wcols;
            uint8_t* row_p = work + static_cast<size_t>(piv) * wcols;
            for (size_t j = col; j < wcols; ++j) {
                const uint8_t tmp = row_c[j];
                row_c[j] = row_p[j];
                row_p[j] = tmp;
            }
        }
        uint8_t* row_c = work + static_cast<size_t>(col) * wcols;
        const uint8_t inv_p = gf8_inv(row_c[col]);
        for (size_t j = col; j < wcols; ++j) {
            row_c[j] = gf8_mul(row_c[j], inv_p);
        }
        for (uint32_t r = 0u; r < n; ++r) {
            if (r == col) continue;
            uint8_t* row_r = work + static_cast<size_t>(r) * wcols;
            const uint8_t f = row_r[col];
            if (f != 0u) {
                for (size_t j = col; j < wcols; ++j) {
                    row_r[j] = static_cast<uint8_t>(row_r[j] ^ gf8_mul(f, row_c[j]));
                }
            }
        }
    }
    for (uint32_t r = 0u; r < n; ++r) {
        memcpy(inv_out + static_cast<size_t>(r) * n,
               work + static_cast<size_t>(r) * wcols + n,
               n);
    }
    return true;
}

// Build Poly = I + L^13 + L^14 + 0x07 * L^16 (dim = 16 * kc <= 256) and invert into invP.
// `poly_ws` requires (dim*dim + 2*dim*dim + 2*dim) bytes <= 197,120 B.
LYNX_NOINLINE bool build_kc_poly_inv(
    uint32_t       kc,
    const uint8_t* Q_16x16,
    const uint8_t* R_s,
    const uint8_t* crows,
    uint8_t*       invP_out,
    uint8_t*       poly_ws) noexcept {
    const uint32_t dim = 16u * kc;
    const size_t dim_sq = static_cast<size_t>(dim) * dim;
    uint8_t* poly = poly_ws;
    uint8_t* work = poly + dim_sq;
    uint8_t* cur  = work + 2u * dim_sq;
    uint8_t* nxt  = cur + dim;

    memset(poly, 0, dim_sq);
    for (uint32_t col = 0u; col < dim; ++col) {
        memset(cur, 0, dim);
        cur[col] = 1u;
        poly[static_cast<size_t>(col) * dim + col] ^= 1u;
        for (uint32_t step = 1u; step <= 16u; ++step) {
            memset(nxt, 0, dim);
            for (uint32_t li = 0u; li < kc; ++li) {
                for (uint32_t mi = 0u; mi < kc; ++mi) {
                    const uint8_t q = Q_16x16[li * 16u + mi];
                    if (q == 0u) continue;
                    const uint32_t cm = R_s[crows[mi]];
                    const uint32_t b_in = mi * 16u;
                    const uint32_t b_out = li * 16u;
                    for (uint32_t p = 0u; p < 16u; ++p) {
                        const uint8_t v = cur[b_in + (p ^ cm)];
                        if (v != 0u) {
                            nxt[b_out + p] = static_cast<uint8_t>(nxt[b_out + p] ^ gf8_mul(q, v));
                        }
                    }
                }
            }
            uint8_t* sw = cur;
            cur = nxt;
            nxt = sw;
            if (step == 13u || step == 14u) {
                for (uint32_t i = 0u; i < dim; ++i) {
                    poly[static_cast<size_t>(i) * dim + col] ^= cur[i];
                }
            } else if (step == 16u) {
                for (uint32_t i = 0u; i < dim; ++i) {
                    if (cur[i] != 0u) {
                        poly[static_cast<size_t>(i) * dim + col] = static_cast<uint8_t>(
                            poly[static_cast<size_t>(i) * dim + col] ^ gf8_mul(0x07u, cur[i]));
                    }
                }
            }
        }
    }
    return diag_gf8_mat_inv(poly, invP_out, dim, work);
}

void sort_ranges_by_node_off(lynx_range_t* arr, size_t n) noexcept {
    // Simple insertion/Shell sort (zero recursion, zero stack bloat, deterministic).
    size_t gap = n / 2u;
    while (gap > 0u) {
        for (size_t i = gap; i < n; ++i) {
            const lynx_range_t key = arr[i];
            size_t j = i;
            while (j >= gap) {
                const lynx_range_t& prev = arr[j - gap];
                const bool gt = (prev.node > key.node) ||
                                (prev.node == key.node && prev.off > key.off) ||
                                (prev.node == key.node && prev.off == key.off && prev.len > key.len);
                if (!gt) break;
                arr[j] = prev;
                j -= gap;
            }
            arr[j] = key;
        }
        gap /= 2u;
    }
}

} // namespace

size_t t16_diag_phys_byte_off(
    uint32_t ext_node,
    size_t   subpacket_bytes,
    uint32_t logical_plane,
    size_t   logical_byte_off) noexcept {
    const size_t l_sec = subpacket_bytes >> 12u;
    const size_t u_sec = logical_byte_off >> 12u;
    const size_t rem   = logical_byte_off & 4095u;
    const uint32_t a   = ext_bank(ext_node);
    const uint32_t g   = ext_grp(ext_node);
    const size_t delta = (static_cast<size_t>(a) * l_sec) / 5u;
    const size_t phys_u = (u_sec + delta >= l_sec) ? (u_sec + delta - l_sec) : (u_sec + delta);
    const size_t slot   = static_cast<size_t>(logical_plane ^ g);
    return ((slot * l_sec + phys_u) << 12u) + rem;
}

void t16_diag_pack_shard_tile(
    uint32_t       ext_node,
    const uint8_t* src_shard,
    uint8_t*       dst_tile,
    size_t         full_sub_bytes,
    size_t         sub_off,
    size_t         cur_sub_len) noexcept {
    const size_t l_sec       = full_sub_bytes >> 12u;
    const uint32_t a         = ext_bank(ext_node);
    const uint32_t g         = ext_grp(ext_node);
    const size_t delta_bytes = ((static_cast<size_t>(a) * l_sec) / 5u) << 12u;
    size_t rot_off = sub_off + delta_bytes;
    if (rot_off >= full_sub_bytes) {
        rot_off -= full_sub_bytes;
    }
    const size_t tail_cap = full_sub_bytes - rot_off;
    const size_t len1     = (cur_sub_len <= tail_cap) ? cur_sub_len : tail_cap;
    const size_t len2     = cur_sub_len - len1;

    for (uint32_t t = 0u; t < kT16Alpha; ++t) {
        const uint8_t* slot_ptr = src_shard + static_cast<size_t>(t ^ g) * full_sub_bytes;
        uint8_t* dst_t          = dst_tile + static_cast<size_t>(t) * cur_sub_len;
        memcpy(dst_t, slot_ptr + rot_off, len1);
        if (len2 > 0u) {
            memcpy(dst_t + len1, slot_ptr, len2);
        }
    }
}

void t16_diag_unpack_shard_tile(
    uint32_t       ext_node,
    const uint8_t* src_tile,
    uint8_t*       dst_shard,
    size_t         full_sub_bytes,
    size_t         sub_off,
    size_t         cur_sub_len) noexcept {
    const size_t l_sec       = full_sub_bytes >> 12u;
    const uint32_t a         = ext_bank(ext_node);
    const uint32_t g         = ext_grp(ext_node);
    const size_t delta_bytes = ((static_cast<size_t>(a) * l_sec) / 5u) << 12u;
    size_t rot_off = sub_off + delta_bytes;
    if (rot_off >= full_sub_bytes) {
        rot_off -= full_sub_bytes;
    }
    const size_t tail_cap = full_sub_bytes - rot_off;
    const size_t len1     = (cur_sub_len <= tail_cap) ? cur_sub_len : tail_cap;
    const size_t len2     = cur_sub_len - len1;

    for (uint32_t t = 0u; t < kT16Alpha; ++t) {
        uint8_t* slot_ptr    = dst_shard + static_cast<size_t>(t ^ g) * full_sub_bytes;
        const uint8_t* src_t = src_tile + static_cast<size_t>(t) * cur_sub_len;
        memcpy(slot_ptr + rot_off, src_t, len1);
        if (len2 > 0u) {
            memcpy(slot_ptr, src_t + len1, len2);
        }
    }
}

uint16_t t16_diag_logical_to_phys_plane_mask(
    uint32_t ext_node,
    uint16_t logical_mask) noexcept {
    const uint32_t g = ext_grp(ext_node);
    uint16_t phys = 0u;
    for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
        if (((logical_mask >> pl) & 1u) != 0u) {
            phys = static_cast<uint16_t>(phys | static_cast<uint16_t>(1u << (pl ^ g)));
        }
    }
    return phys;
}

LynxResult t16_diag_encode_simd(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             data_shards,
    uint8_t* const*                   parity_shards,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_diag_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = t16_simd_encode_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    // 64 stripes = 1,024 B divides 4,096 B evenly (0 sector boundary crossings, +0 B ws!).
    static constexpr size_t kDiagEncStripes  = 64u;
    static constexpr size_t kDiagTileMaxBytes = kDiagEncStripes * kT16SymbolBytes;
    uint8_t* ptr    = static_cast<uint8_t*>(ws);
    uint8_t* U_buf  = ptr; ptr += align64_const(120u * kDiagTileMaxBytes);
    uint8_t* D_buf  = ptr; ptr += align64_const(120u * kDiagTileMaxBytes);
    uint8_t* y0_buf = ptr; ptr += align64_const(16u * kDiagTileMaxBytes);
    uint8_t* dx_buf = ptr; ptr += align64_const(16u * kDiagTileMaxBytes);
    uint8_t* tmp_aos = ptr;

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const size_t l_sec       = subpacket_bytes >> 12u;
    size_t delta_sec[5];
    for (uint32_t a = 0u; a < 5u; ++a) {
        delta_sec[a] = (static_cast<size_t>(a) * l_sec) / 5u;
    }

    const uint8_t* data_in[kT16K];
    uint8_t* y0_ptrs[kT16R];
    uint8_t* dx_ptrs[kT16R];
    for (uint32_t g = 0u; g < kT16R; ++g) {
        y0_ptrs[g] = y0_buf + static_cast<size_t>(g) * kDiagTileMaxBytes;
        dx_ptrs[g] = dx_buf + static_cast<size_t>(g) * kDiagTileMaxBytes;
    }

    for (size_t st = 0u; st < num_stripes; st += kDiagEncStripes) {
        const size_t n_st     = (num_stripes - st < kDiagEncStripes) ? (num_stripes - st) : kDiagEncStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t u_sec    = byte_off >> 12u;
        const size_t rem      = byte_off & 4095u;

        size_t bank_in_slot_off[5];
        for (uint32_t a = 0u; a < 5u; ++a) {
            const size_t pu = (u_sec + delta_sec[a] >= l_sec)
                                  ? (u_sec + delta_sec[a] - l_sec)
                                  : (u_sec + delta_sec[a]);
            bank_in_slot_off[a] = (pu << 12u) + rem;
        }

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            for (uint32_t d = 0u; d < kT16K; ++d) {
                const uint32_t a = 1u + (d >> 4u);
                const uint32_t g = d & 15u;
                data_in[d] = data_shards[d] +
                             static_cast<size_t>(t ^ g) * subpacket_bytes +
                             bank_in_slot_off[a];
            }
            diag_run_cauchy145(plan, kt, data_in, y0_ptrs, dx_ptrs, true, n_bytes);

            // Parity bank a == 0 has delta_0 == 0, and logical plane pl on parity p sits at slot (pl ^ p).
            // Diagonal p == t: slot = (t ^ t) == 0!
            kt.e16_mul_z_inv_aos(y0_ptrs[t], tmp_aos, n_bytes);
            kt.xor_diff(dx_ptrs[t], tmp_aos, parity_shards[t] + byte_off, n_bytes);

            for (uint32_t g = t + 1u; g < kT16Alpha; ++g) {
                const size_t pidx = static_cast<size_t>(pair_idx16(t, g)) * kDiagTileMaxBytes;
                memcpy(U_buf + pidx, y0_ptrs[g], n_bytes);
                memcpy(D_buf + pidx, dx_ptrs[g], n_bytes);
            }

            // Coupled off-diagonal pair (p, t) & (t, p): BOTH sit at physical slot (p ^ t)!
            for (uint32_t p = 0u; p < t; ++p) {
                const size_t pidx = static_cast<size_t>(pair_idx16(p, t)) * kDiagTileMaxBytes;
                const size_t pt_slot_off = static_cast<size_t>(p ^ t) * subpacket_bytes + byte_off;
                lynx_internal::e16_coupled_pair_inv_shift_dispatch(
                    static_cast<lynx_isa_t>(kt.isa),
                    U_buf + pidx,
                    y0_ptrs[p],
                    dx_ptrs[p],
                    D_buf + pidx,
                    parity_shards[p] + pt_slot_off,
                    parity_shards[t] + pt_slot_off,
                    n_bytes);
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult t16_diag_verify_simd(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_diag_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    static constexpr size_t kVerStripes   = 64u;
    static constexpr size_t kVerTileBytes = kVerStripes * kT16SymbolBytes;
    static constexpr size_t kNeedWs =
        2u * align64_const(120u * kVerTileBytes) +
        2u * align64_const(16u * kVerTileBytes) +
        3u * align64_const(kVerTileBytes);
    if (ws == nullptr || ws_bytes < kNeedWs) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t* ptr      = static_cast<uint8_t*>(ws);
    uint8_t* GY_saved = ptr; ptr += align64_const(120u * kVerTileBytes);
    uint8_t* S_saved  = ptr; ptr += align64_const(120u * kVerTileBytes);
    uint8_t* y0_buf   = ptr; ptr += align64_const(16u * kVerTileBytes);
    uint8_t* dx_buf   = ptr; ptr += align64_const(16u * kVerTileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64_const(kVerTileBytes);
    uint8_t* s_now    = ptr; ptr += align64_const(kVerTileBytes);
    uint8_t* gy_now   = ptr;

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const size_t l_sec       = subpacket_bytes >> 12u;
    size_t delta_sec[5];
    for (uint32_t a = 0u; a < 5u; ++a) {
        delta_sec[a] = (static_cast<size_t>(a) * l_sec) / 5u;
    }

    const uint8_t* data_in[kT16K];
    uint8_t* y0_ptrs[kT16R];
    uint8_t* dx_ptrs[kT16R];
    for (uint32_t g = 0u; g < kT16R; ++g) {
        y0_ptrs[g] = y0_buf + static_cast<size_t>(g) * kVerTileBytes;
        dx_ptrs[g] = dx_buf + static_cast<size_t>(g) * kVerTileBytes;
    }

    for (size_t st = 0u; st < num_stripes; st += kVerStripes) {
        const size_t n_st     = (num_stripes - st < kVerStripes) ? (num_stripes - st) : kVerStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t u_sec    = byte_off >> 12u;
        const size_t rem      = byte_off & 4095u;

        size_t bank_in_slot_off[5];
        for (uint32_t a = 0u; a < 5u; ++a) {
            const size_t pu = (u_sec + delta_sec[a] >= l_sec)
                                  ? (u_sec + delta_sec[a] - l_sec)
                                  : (u_sec + delta_sec[a]);
            bank_in_slot_off[a] = (pu << 12u) + rem;
        }

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            for (uint32_t d = 0u; d < kT16K; ++d) {
                const uint32_t a = 1u + (d >> 4u);
                const uint32_t g = d & 15u;
                data_in[d] = shards[d] +
                             static_cast<size_t>(t ^ g) * subpacket_bytes +
                             bank_in_slot_off[a];
            }
            diag_run_cauchy145(plan, kt, data_in, y0_ptrs, dx_ptrs, true, n_bytes);

            // Diagonal p == t (slot 0 on shards[64 + t]):
            {
                const uint8_t* par_t = shards[kT16K + t] + byte_off;
                kt.xor_diff(par_t, dx_ptrs[t], tmp_aos, n_bytes);
                kt.xor_diff(tmp_aos, y0_ptrs[t], s_now, n_bytes);
                kt.e16_mul_gamma_aos(tmp_aos, gy_now, n_bytes);
                if (memcmp(s_now, gy_now, n_bytes) != 0) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }

            for (uint32_t p = 0u; p < t; ++p) {
                const size_t idx_off = static_cast<size_t>(pair_idx16(p, t)) * kVerTileBytes;
                const uint8_t* par_p = shards[kT16K + p] +
                                       static_cast<size_t>(t ^ p) * subpacket_bytes +
                                       byte_off;
                kt.xor_diff(par_p, dx_ptrs[p], tmp_aos, n_bytes);
                kt.xor_diff(tmp_aos, y0_ptrs[p], s_now, n_bytes);
                if (memcmp(s_now, GY_saved + idx_off, n_bytes) != 0) {
                    return LYNX_INTEGRITY_FAILURE;
                }
                kt.e16_mul_gamma_aos(tmp_aos, gy_now, n_bytes);
                if (memcmp(S_saved + idx_off, gy_now, n_bytes) != 0) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }

            for (uint32_t g = t + 1u; g < kT16Alpha; ++g) {
                const size_t idx_off = static_cast<size_t>(pair_idx16(t, g)) * kVerTileBytes;
                const uint8_t* par_g = shards[kT16K + g] +
                                       static_cast<size_t>(t ^ g) * subpacket_bytes +
                                       byte_off;
                kt.xor_diff(par_g, dx_ptrs[g], tmp_aos, n_bytes);
                kt.xor_diff(tmp_aos, y0_ptrs[g], S_saved + idx_off, n_bytes);
                kt.e16_mul_gamma_aos(tmp_aos, GY_saved + idx_off, n_bytes);
            }
        }
    }
    return LYNX_SUCCESS;
}

size_t t16_diag_repair_extra_ws_bytes() noexcept {
    // 12 * 64 KiB target lane tiles + 64B-aligned helper_planes[80][16] (10,240 B).
    return static_cast<size_t>(kT16MaxDistinctRepair) * kT16DiagMinShardBytes +
           align64_const(kT16N * kT16Alpha * sizeof(const uint8_t*));
}

size_t t16_diag_decode_extra_ws_bytes() noexcept {
    // (80 input + 16 output) * 64 KiB lane tiles + 128 KiB hoisted T16ErasureDecodePlan.
    return static_cast<size_t>(kT16N + kT16R) * kT16DiagMinShardBytes +
           align64_const(sizeof(T16ErasureDecodePlan));
}

LYNX_NOINLINE LynxResult t16_diag_repair_subk_planes(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint32_t*                   targets_ext,
    uint32_t                          target_count,
    const uint8_t* const              logical_helper_planes[kT16N][kT16Alpha],
    uint8_t* const*                   target_outs,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_diag_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target_count == 0u || target_count > kT16MaxDistinctRepair) {
        return LYNX_INVALID_ARGUMENT;
    }
    const size_t extra = t16_diag_repair_extra_ws_bytes();
    if (ws == nullptr || ws_bytes < extra + kT16InternalRepairWsBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(ws);
    uint8_t* tile_outs[kT16MaxDistinctRepair];
    for (uint32_t ti = 0u; ti < target_count; ++ti) {
        tile_outs[ti] = ws_u8 + static_cast<size_t>(ti) * kT16DiagMinShardBytes;
    }
    const size_t hp_off = static_cast<size_t>(kT16MaxDistinctRepair) * kT16DiagMinShardBytes;
    using PlaneRow = const uint8_t*[kT16Alpha];
    auto* lane_hp = static_cast<PlaneRow*>(
        memmove(ws_u8 + hp_off, ws_u8 + hp_off, kT16N * sizeof(PlaneRow)));
    void*  sub_ws       = ws_u8 + extra;
    size_t sub_ws_bytes = ws_bytes - extra;

    const size_t l_sec = subpacket_bytes >> 12u;
    size_t delta_sec[5];
    for (uint32_t a = 0u; a < 5u; ++a) {
        delta_sec[a] = (static_cast<size_t>(a) * l_sec) / 5u;
    }

    for (size_t u = 0u; u < l_sec; ++u) {
        size_t off_a[5];
        for (uint32_t a = 0u; a < 5u; ++a) {
            const size_t pu = (u + delta_sec[a] >= l_sec) ? (u + delta_sec[a] - l_sec) : (u + delta_sec[a]);
            off_a[a] = pu << 12u;
        }
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const size_t oa = off_a[ext_bank(j)];
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const uint8_t* base_p = logical_helper_planes[j][pl];
                lane_hp[j][pl] = (base_p != nullptr) ? (base_p + oa) : nullptr;
            }
        }

        uint32_t* read_ptr = (u == 0u) ? out_planes_read : nullptr;
        LynxResult rc = LYNX_INTERNAL_ERROR;
        if (target_count == 1u) {
            rc = t16_repair_single_planes_subws(
                plan, kt, targets_ext[0], lane_hp, tile_outs[0],
                kT16DiagSectorBytes, sub_ws, sub_ws_bytes, read_ptr);
        } else if (target_count == 2u) {
            const uint32_t t1 = targets_ext[0];
            const uint32_t t2 = targets_ext[1];
            if (t16_ext_group(t1) != t16_ext_group(t2)) {
                rc = t16_repair_two_cross_group_planes_subws(
                    plan, kt, t1, t2, lane_hp, tile_outs[0], tile_outs[1],
                    kT16DiagSectorBytes, sub_ws, sub_ws_bytes, read_ptr);
            } else {
                rc = t16_repair_two_same_group_planes_subws(
                    plan, kt, t1, t2, lane_hp, tile_outs[0], tile_outs[1],
                    kT16DiagSectorBytes, sub_ws, sub_ws_bytes, read_ptr);
            }
        } else {
            rc = t16_repair_distinct_groups_planes_subws(
                plan, kt, targets_ext, target_count, lane_hp, tile_outs,
                kT16DiagSectorBytes, sub_ws, sub_ws_bytes, read_ptr);
        }
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        for (uint32_t ti = 0u; ti < target_count; ++ti) {
            t16_diag_unpack_shard_tile(
                targets_ext[ti], tile_outs[ti], target_outs[ti],
                subpacket_bytes, u << 12u, kT16DiagSectorBytes);
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult t16_diag_decode_erasures_staged(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    const uint32_t*                   erasure_pos_ext,
    uint32_t                          erasure_count,
    size_t                            subpacket_bytes,
    uint8_t* const*                   staged_outs,
    void*                             ws,
    size_t                            ws_bytes,
    bool                              skip_final_verify) noexcept {
    const LynxResult sz_r = check_diag_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (erasure_count == 0u) {
        return skip_final_verify
                   ? LYNX_SUCCESS
                   : t16_diag_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    if (erasure_count > kT16R) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t extra = t16_diag_decode_extra_ws_bytes();
    const size_t req_dec = t16_simd_decode_ws_bytes();
    if (ws == nullptr || ws_bytes < extra + req_dec) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(ws);
    uint8_t* tile_base = ws_u8;
    const size_t dp_off = static_cast<size_t>(kT16N + kT16R) * kT16DiagMinShardBytes;
    auto* dp_slot = static_cast<T16ErasureDecodePlan*>(
        memmove(ws_u8 + dp_off, ws_u8 + dp_off, sizeof(T16ErasureDecodePlan)));
    void*  sub_ws       = ws_u8 + extra;
    size_t sub_ws_bytes = ws_bytes - extra;

    const T16ErasureDecodePlan* pre_plan = nullptr;
    if (build_t16_erasure_decode_plan(
            plan, kt, erasure_pos_ext, erasure_count, dp_slot, sub_ws, sub_ws_bytes)) {
        pre_plan = dp_slot;
    }

    uint8_t is_erased[kT16N] = {};
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos_ext[i]] = 1u;
    }

    const uint8_t* in_ptrs[kT16N];
    uint8_t*       out_ptrs[kT16R];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        out_ptrs[i] = tile_base + static_cast<size_t>(kT16N + i) * kT16DiagMinShardBytes;
    }

    const size_t l_sec = subpacket_bytes >> 12u;
    for (size_t u = 0u; u < l_sec; ++u) {
        const size_t sub_off = u << 12u;
        for (uint32_t j = 0u; j < kT16N; ++j) {
            if (is_erased[j] != 0u) {
                in_ptrs[j] = nullptr;
            } else {
                uint8_t* dst_t = tile_base + static_cast<size_t>(j) * kT16DiagMinShardBytes;
                t16_diag_pack_shard_tile(j, shards[j], dst_t, subpacket_bytes, sub_off, kT16DiagSectorBytes);
                in_ptrs[j] = dst_t;
            }
        }
        const LynxResult rc = t16_decode_erasures_staged_simd(
            plan, kt, in_ptrs, erasure_pos_ext, erasure_count,
            kT16DiagSectorBytes, out_ptrs, sub_ws, sub_ws_bytes,
            skip_final_verify, nullptr, nullptr, pre_plan);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            t16_diag_unpack_shard_tile(
                erasure_pos_ext[i], out_ptrs[i], staged_outs[i],
                subpacket_bytes, sub_off, kT16DiagSectorBytes);
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult t16_diag_locate_and_heal_one(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    size_t                            subpacket_bytes,
    uint8_t*                          staged_out,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_err_node) noexcept {
    const LynxResult sz_r = check_diag_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t extra = t16_diag_decode_extra_ws_bytes();
    const size_t req_dec = t16_simd_decode_ws_bytes();
    if (ws == nullptr || ws_bytes < extra + req_dec) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t* ws_u8     = static_cast<uint8_t*>(ws);
    uint8_t* tile_base = ws_u8;
    void*    sub_ws    = ws_u8 + extra;
    size_t   sub_bytes = ws_bytes - extra;

    const uint8_t* in_ptrs[kT16N];
    const size_t l_sec = subpacket_bytes >> 12u;
    uint32_t cand_node = kT16N;

    for (size_t u = 0u; u < l_sec; ++u) {
        const size_t sub_off = u << 12u;
        for (uint32_t j = 0u; j < kT16N; ++j) {
            uint8_t* dst_t = tile_base + static_cast<size_t>(j) * kT16DiagMinShardBytes;
            t16_diag_pack_shard_tile(j, shards[j], dst_t, subpacket_bytes, sub_off, kT16DiagSectorBytes);
            in_ptrs[j] = dst_t;
        }
        uint32_t lane_cand = kT16N;
        const LynxResult lrc = t16_locate_one(
            plan, kt, in_ptrs, kT16DiagSectorBytes, sub_ws, sub_bytes, &lane_cand);
        if (lrc != LYNX_SUCCESS) {
            return lrc;
        }
        if (lane_cand < kT16N) {
            if (cand_node == kT16N) {
                cand_node = lane_cand;
            } else if (cand_node != lane_cand) {
                return LYNX_UNCORRECTABLE;
            }
        }
    }

    if (cand_node == kT16N) {
        *out_err_node = kT16N;
        return LYNX_SUCCESS;
    }

    // Reconstruct candidate node across all L lanes and verify full parity equations.
    uint8_t* out_arr[1] = {staged_out};
    const LynxResult drc = t16_diag_decode_erasures_staged(
        plan, kt, shards, &cand_node, 1u, subpacket_bytes, out_arr, ws, ws_bytes, false);
    if (drc != LYNX_SUCCESS) {
        return LYNX_UNCORRECTABLE;
    }
    *out_err_node = cand_node;
    return LYNX_SUCCESS;
}

// ============================================================================
// Diagonal-MDS Common-Range / Sector-Mask Burst Planner & 8-ISA MT Solver
// ============================================================================

bool t16_diag_has_unavailable_resident(
    const lynx_mask_t&      unavailable,
    uint32_t                n_nodes,
    const lynx_io_limits_t* limits) noexcept {
    if (limits == nullptr || limits->resident == nullptr || limits->resident_count == 0u) {
        return false;
    }
    for (size_t i = 0u; i < limits->resident_count; ++i) {
        const uint32_t nd = limits->resident[i].node;
        if (nd < n_nodes && mask_bit(unavailable, nd)) {
            return true;
        }
    }
    return false;
}

LynxResult t16_diag_burst_bounds(
    uint64_t                shard_bytes,
    const lynx_io_limits_t* limits,
    size_t*                 out_max_raw_exact,
    size_t*                 out_max_outputs,
    size_t*                 out_prep_bytes,
    size_t*                 out_plan_scratch_bytes) noexcept {
    if (shard_bytes < kT16DiagMinShardBytes || (shard_bytes % kT16DiagMinShardBytes) != 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (shard_bytes > static_cast<uint64_t>(SIZE_MAX)) {
        return LYNX_OVERFLOW;
    }
    const size_t total_sec = static_cast<size_t>(shard_bytes >> 12u);
    const size_t l_sec     = total_sec >> 4u;
    const size_t max_runs_per_node = (total_sec / 2u) + 1u;

    size_t max_raw_exact = 0u;
    if (!checked_mul_sz(kT16N, max_runs_per_node, &max_raw_exact)) {
        return LYNX_OVERFLOW;
    }
    const size_t max_outputs = max_raw_exact;

    size_t lanes_b = 0u;
    size_t prep_b  = 0u;
    if (!checked_mul_sz(l_sec, sizeof(T16DiagLanePlan), &lanes_b) ||
        !checked_add_sz(align64_const(sizeof(T16DiagPreparedBurstPlan)), lanes_b, &prep_b) ||
        !checked_align64_sz(prep_b, &prep_b)) {
        return LYNX_OVERFLOW;
    }

    // Scratch layout for t16_diag_plan_burst_repair:
    //   - intact_grid[80 * total_sec] + need_grid[80 * total_sec] (2 * 80 * N bytes)
    //   - res_copy[resident_count] (for sorting/merging resident ranges)
    //   - poly_ws (200 KiB worst-case kc <= 16 Poly + invP setup buffer)
    const size_t res_cnt = (limits != nullptr) ? limits->resident_count : 0u;
    size_t grid_b = 0u, two_grid = 0u, res_b = 0u, scratch_b = 0u;
    if (!checked_mul_sz(kT16N, total_sec, &grid_b) ||
        !checked_align64_sz(grid_b, &grid_b) ||
        !checked_mul_sz(grid_b, 2u, &two_grid) ||
        !checked_mul_sz(res_cnt, sizeof(lynx_range_t), &res_b) ||
        !checked_align64_sz(res_b, &res_b) ||
        !checked_add_sz(two_grid, res_b, &scratch_b) ||
        !checked_add_sz(scratch_b, 204800u, &scratch_b)) {
        return LYNX_OVERFLOW;
    }

    *out_max_raw_exact      = max_raw_exact;
    *out_max_outputs        = max_outputs;
    *out_prep_bytes         = prep_b;
    *out_plan_scratch_bytes = scratch_b;
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult t16_diag_plan_burst_repair(
    const FlatT16Plan&      plan,
    uint64_t                shard_bytes,
    const lynx_mask_t&      unavailable,
    const lynx_mask_t&      wanted,
    const lynx_io_limits_t* limits,
    void*                   scratch,
    size_t                  scratch_bytes,
    lynx_range_t*           out_raw_exact,
    size_t                  raw_exact_cap,
    size_t*                 out_raw_exact_count,
    lynx_range_t*           out_outputs,
    size_t                  outputs_cap,
    size_t*                 out_output_count,
    lynx_io_limits_t*       out_coalesce_limits,
    lynx_range_t*           out_filtered_resident,
    size_t*                 out_filtered_resident_count,
    void*                   out_prep,
    size_t                  prep_bytes) noexcept {
    size_t req_ex = 0u, req_out = 0u, req_prep = 0u, req_sc = 0u;
    const LynxResult brc = t16_diag_burst_bounds(
        shard_bytes, limits, &req_ex, &req_out, &req_prep, &req_sc);
    if (brc != LYNX_SUCCESS) {
        return brc;
    }
    if (scratch == nullptr || scratch_bytes < req_sc) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (out_prep == nullptr || prep_bytes < req_prep ||
        out_raw_exact == nullptr || raw_exact_cap < req_ex ||
        out_outputs == nullptr || outputs_cap < req_out) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    if (limits == nullptr) {
        return LYNX_UNCORRECTABLE;
    }

    const size_t total_sec = static_cast<size_t>(shard_bytes >> 12u);
    const size_t l_sec     = total_sec >> 4u;
    size_t grid_a64 = 0u;
    (void)checked_align64_sz(kT16N * total_sec, &grid_a64);

    uint8_t* sc_u8      = static_cast<uint8_t*>(scratch);
    uint8_t* intact     = start_pod_u8(sc_u8, kT16N * total_sec);
    uint8_t* need_read  = start_pod_u8(sc_u8 + grid_a64, kT16N * total_sec);
    size_t res_b_a64 = 0u;
    (void)checked_align64_sz(limits->resident_count * sizeof(lynx_range_t), &res_b_a64);
    lynx_range_t* res_sorted = start_pod_range(sc_u8 + 2u * grid_a64, limits->resident_count);
    uint8_t* poly_ws    = start_pod_u8(sc_u8 + 2u * grid_a64 + res_b_a64, 200704u);

    // 1. Validate limits->resident, filter out unavailable-node entries for A2 coalescer,
    //    and mark intact 4 KiB sectors across all 80 nodes.
    size_t filt_cnt = 0u;
    for (size_t i = 0u; i < limits->resident_count; ++i) {
        const lynx_range_t& r = limits->resident[i];
        if (r.role != LYNX_STORED || r.node >= kT16N ||
            r.off > shard_bytes || r.len > shard_bytes - r.off) {
            return LYNX_BAD_SLICE;
        }
        res_sorted[i] = r;
        if (!mask_bit(unavailable, r.node) && out_filtered_resident != nullptr) {
            out_filtered_resident[filt_cnt++] = r;
        }
    }
    if (out_filtered_resident_count != nullptr) {
        *out_filtered_resident_count = filt_cnt;
    }
    if (out_coalesce_limits != nullptr) {
        *out_coalesce_limits = *limits;
        out_coalesce_limits->overread_budget = 0u;
        out_coalesce_limits->resident        = (filt_cnt > 0u) ? out_filtered_resident : nullptr;
        out_coalesce_limits->resident_count  = filt_cnt;
    }

    for (uint32_t nd = 0u; nd < kT16N; ++nd) {
        uint8_t* row = intact + static_cast<size_t>(nd) * total_sec;
        if (!mask_bit(unavailable, nd)) {
            memset(row, 1, total_sec);
        } else {
            memset(row, 0, total_sec);
        }
    }

    if (limits->resident_count > 0u) {
        sort_ranges_by_node_off(res_sorted, limits->resident_count);
        size_t i = 0u;
        while (i < limits->resident_count) {
            const uint32_t nd = res_sorted[i].node;
            if (!mask_bit(unavailable, nd)) {
                while (i < limits->resident_count && res_sorted[i].node == nd) ++i;
                continue;
            }
            uint8_t* row = intact + static_cast<size_t>(nd) * total_sec;
            while (i < limits->resident_count && res_sorted[i].node == nd) {
                if (res_sorted[i].len == 0u) {
                    ++i;
                    continue;
                }
                uint64_t cur_lo = res_sorted[i].off;
                uint64_t cur_hi = cur_lo + res_sorted[i].len;
                ++i;
                while (i < limits->resident_count && res_sorted[i].node == nd) {
                    if (res_sorted[i].len == 0u) {
                        ++i;
                        continue;
                    }
                    if (res_sorted[i].off <= cur_hi) {
                        const uint64_t end_i = res_sorted[i].off + res_sorted[i].len;
                        if (end_i > cur_hi) cur_hi = end_i;
                        ++i;
                    } else {
                        break;
                    }
                }
                const uint64_t ps_lo = (cur_lo + 4095ULL) >> 12u;
                const uint64_t ps_hi = cur_hi >> 12u;
                for (uint64_t ps = ps_lo; ps < ps_hi && ps < total_sec; ++ps) {
                    row[static_cast<size_t>(ps)] = 1u;
                }
            }
        }
    }

    // 2. Emit maximal contiguous erased 4 KiB sector ranges on `wanted` nodes.
    size_t out_cnt = 0u;
    uint64_t out_bytes_sum = 0u;
    for (uint32_t nd = 0u; nd < kT16N; ++nd) {
        if (!mask_bit(wanted, nd)) continue;
        const uint8_t* row = intact + static_cast<size_t>(nd) * total_sec;
        size_t ps = 0u;
        while (ps < total_sec) {
            if (row[ps] != 0u) {
                ++ps;
                continue;
            }
            const size_t start = ps;
            while (ps < total_sec && row[ps] == 0u) {
                ++ps;
            }
            if (out_cnt >= outputs_cap) {
                return LYNX_STORAGE_TOO_SMALL;
            }
            const uint64_t rlen = static_cast<uint64_t>(ps - start) << 12u;
            out_outputs[out_cnt].node = nd;
            out_outputs[out_cnt].role = LYNX_STORED;
            out_outputs[out_cnt].off  = static_cast<uint64_t>(start) << 12u;
            out_outputs[out_cnt].len  = rlen;
            out_bytes_sum += rlen;
            ++out_cnt;
        }
    }
    if (out_cnt == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    // 3. Plan algebraic Diagonal-MDS recovery per lane u in [0, l_sec).
    memset(out_prep, 0, req_prep);
    auto* prep = static_cast<T16DiagPreparedBurstPlan*>(
        memmove(out_prep, out_prep, sizeof(T16DiagPreparedBurstPlan)));
    T16DiagLanePlan* lanes = get_mut_lanes(prep, static_cast<uint32_t>(l_sec));

    memset(need_read, 0, kT16N * total_sec);
    size_t delta_sec[5];
    for (uint32_t a = 0u; a < 5u; ++a) {
        delta_sec[a] = (static_cast<size_t>(a) * l_sec) / 5u;
    }

    uint32_t active_lanes = 0u;
    uint32_t max_kc = 0u;

    for (size_t u = 0u; u < l_sec; ++u) {
        T16DiagLanePlan& lp = lanes[u];
        memset(&lp, 0, sizeof(lp));

        size_t ps_ab[5][16];
        bool   lane_has_wanted = false;
        uint32_t total_miss_diags = 0u;

        for (uint32_t a = 0u; a < 5u; ++a) {
            const size_t pu = (u + delta_sec[a] >= l_sec) ? (u + delta_sec[a] - l_sec) : (u + delta_sec[a]);
            uint16_t bmask = 0u;
            for (uint32_t b = 0u; b < kT16Alpha; ++b) {
                const size_t ps = b * l_sec + pu;
                ps_ab[a][b] = ps;
                bool diag_missing = false;
                for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                    const uint32_t nd = bank_grp_to_ext(a, g);
                    if (intact[static_cast<size_t>(nd) * total_sec + ps] == 0u) {
                        diag_missing = true;
                        if (mask_bit(wanted, nd)) {
                            lane_has_wanted = true;
                        }
                    }
                }
                if (diag_missing) {
                    bmask = static_cast<uint16_t>(bmask | static_cast<uint16_t>(1u << b));
                    ++total_miss_diags;
                }
            }
            lp.miss_b_mask[a] = bmask;
        }

        if (total_miss_diags > kT16R) {
            return LYNX_UNCORRECTABLE;
        }
        if (!lane_has_wanted) {
            continue;
        }

        lp.active = 1u;
        ++active_lanes;

        // Partition missing diagonals into data (a in 1..4) and wanted missing parities (a == 0).
        uint16_t data_b_union = 0u;
        uint32_t d = 0u;
        for (uint32_t a = 1u; a <= 4u; ++a) {
            const uint16_t bm = lp.miss_b_mask[a];
            data_b_union = static_cast<uint16_t>(data_b_union | bm);
            for (uint32_t b = 0u; b < kT16Alpha; ++b) {
                if (((bm >> b) & 1u) != 0u) {
                    lp.amiss_a[d] = static_cast<uint8_t>(a);
                    lp.amiss_b[d] = static_cast<uint8_t>(b);
                    ++d;
                }
            }
        }
        lp.d = static_cast<uint8_t>(d);

        uint32_t pm_w_cnt = 0u;
        for (uint32_t s = 0u; s < kT16R; ++s) {
            if (((lp.miss_b_mask[0] >> s) & 1u) != 0u) {
                const size_t ps0 = ps_ab[0][s];
                bool s_wanted = false;
                for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                    const uint32_t nd = bank_grp_to_ext(0u, g);
                    if (mask_bit(wanted, nd) && intact[static_cast<size_t>(nd) * total_sec + ps0] == 0u) {
                        s_wanted = true;
                        break;
                    }
                }
                if (s_wanted) {
                    lp.p_miss_wanted[pm_w_cnt++] = static_cast<uint8_t>(s);
                }
            }
        }
        lp.p_miss_wanted_cnt = static_cast<uint8_t>(pm_w_cnt);

        // Mark all surviving data diagonals in lane u as required helper reads.
        for (uint32_t a = 1u; a <= 4u; ++a) {
            for (uint32_t b = 0u; b < kT16Alpha; ++b) {
                if (((lp.miss_b_mask[a] >> b) & 1u) == 0u) {
                    const size_t ps = ps_ab[a][b];
                    for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                        need_read[static_cast<size_t>(bank_grp_to_ext(a, g)) * total_sec + ps] = 1u;
                    }
                }
            }
        }

        if (d > 0u) {
            // Pick d surviving parity labels R_s[0..d-1]: uncoupled first, coupled last!
            uint32_t r_cnt = 0u;
            for (uint32_t s = 0u; s < kT16R && r_cnt < d; ++s) {
                if (((lp.miss_b_mask[0] >> s) & 1u) == 0u && ((data_b_union >> s) & 1u) == 0u) {
                    lp.R_s[r_cnt++] = static_cast<uint8_t>(s);
                }
            }
            for (uint32_t s = 0u; s < kT16R && r_cnt < d; ++s) {
                if (((lp.miss_b_mask[0] >> s) & 1u) == 0u && ((data_b_union >> s) & 1u) != 0u) {
                    lp.R_s[r_cnt++] = static_cast<uint8_t>(s);
                }
            }
            if (r_cnt < d) {
                return LYNX_UNCORRECTABLE;
            }

            // Mark ONLY the d chosen surviving parity diagonals as required helper reads!
            for (uint32_t ri = 0u; ri < d; ++ri) {
                const size_t ps0 = ps_ab[0][lp.R_s[ri]];
                for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                    need_read[static_cast<size_t>(bank_grp_to_ext(0u, g)) * total_sec + ps0] = 1u;
                }
            }

            // Build & invert d x d Cauchy matrix C[ri, j] = V[R_s[ri] ^ amiss_b[j], 16 * amiss_a[j]].
            uint8_t C_mat[256];
            uint8_t work16[512];
            for (uint32_t ri = 0u; ri < d; ++ri) {
                const uint32_t s = lp.R_s[ri];
                for (uint32_t j = 0u; j < d; ++j) {
                    C_mat[ri * d + j] = plan.V[s ^ lp.amiss_b[j]][16u * lp.amiss_a[j]];
                }
            }
            if (!diag_gf8_mat_inv(C_mat, lp.W, d, work16)) {
                return LYNX_INTERNAL_ERROR;
            }

            uint32_t kc = 0u;
            for (uint32_t ri = 0u; ri < d; ++ri) {
                if (((data_b_union >> lp.R_s[ri]) & 1u) != 0u) {
                    lp.crows[kc++] = static_cast<uint8_t>(ri);
                }
            }
            lp.kc = static_cast<uint8_t>(kc);
            if (kc > max_kc) {
                max_kc = kc;
            }

            if (kc == 1u) {
                const uint32_t r0 = lp.crows[0];
                const uint32_t c0 = lp.R_s[r0];
                uint8_t q = 0u;
                for (uint32_t j = 0u; j < d; ++j) {
                    if (lp.amiss_b[j] == c0) {
                        q = static_cast<uint8_t>(q ^ lp.W[j * d + r0]);
                    }
                }
                lp.r0 = static_cast<uint8_t>(r0);
                lp.c0 = static_cast<uint8_t>(c0);
                lp.q  = q;

                // Precompute alpha = (1 + gamma^2 * q^2)^{-1} in gamma-power basis!
                const uint8_t q2 = gf8_mul(q, q);
                const E16 denom = e16_add(e16_one(), e16_scale(q2, plan.gamma_pows[2]));
                E16 alpha{};
                if (!e16_inv(denom, &alpha)) {
                    return LYNX_INTERNAL_ERROR;
                }
                for (uint32_t k = 0u; k < 16u; ++k) {
                    uint8_t acc = 0u;
                    for (uint32_t row = 0u; row < 16u; ++row) {
                        acc = static_cast<uint8_t>(acc ^ gf8_mul(plan.gp_inv[k][row], alpha.c[row]));
                    }
                    lp.alpha_gamma[k] = acc;
                }
            } else if (kc >= 2u) {
                for (uint32_t li = 0u; li < kc; ++li) {
                    const uint32_t cl = lp.R_s[lp.crows[li]];
                    for (uint32_t mi = 0u; mi < kc; ++mi) {
                        const uint32_t rm = lp.crows[mi];
                        uint8_t sv = 0u;
                        for (uint32_t j = 0u; j < d; ++j) {
                            if (lp.amiss_b[j] == cl) {
                                sv = static_cast<uint8_t>(sv ^ lp.W[j * d + rm]);
                            }
                        }
                        lp.Q[li * 16u + mi] = sv;
                    }
                }
                // Certify Poly = I + L^13 + L^14 + 0x07*L^16 invertibility at plan time!
                uint8_t* dummy_inv = poly_ws + 197120u; // poly_ws has 200,704 B, need <= 65,536 B? Wait: keep inv inside poly_ws!
                (void)dummy_inv;
                // Carve 65,536 B invP + 197,120 B? Wait: poly_ws is 200,704 B, let's check build_kc_poly_inv!
                // In build_kc_poly_inv, `poly` (<= 65,536 B) is dead once `diag_gf8_mat_inv` copies `poly` into `work`,
                // so writing `invP_out` into `poly` aliases safely AFTER `diag_gf8_mat_inv` finishes Gaussian elimination!
                if (!build_kc_poly_inv(kc, lp.Q, lp.R_s, lp.crows, poly_ws, poly_ws)) {
                    return LYNX_UNCORRECTABLE;
                }
            }
        }
    }

    // 4. Emit maximal contiguous helper read ranges `out_raw_exact` sorted by (node, off).
    size_t raw_cnt = 0u;
    for (uint32_t nd = 0u; nd < kT16N; ++nd) {
        const uint8_t* row = need_read + static_cast<size_t>(nd) * total_sec;
        size_t ps = 0u;
        while (ps < total_sec) {
            if (row[ps] == 0u) {
                ++ps;
                continue;
            }
            const size_t start = ps;
            while (ps < total_sec && row[ps] != 0u) {
                ++ps;
            }
            if (raw_cnt >= raw_exact_cap) {
                return LYNX_STORAGE_TOO_SMALL;
            }
            out_raw_exact[raw_cnt].node = nd;
            out_raw_exact[raw_cnt].role = LYNX_STORED;
            out_raw_exact[raw_cnt].off  = static_cast<uint64_t>(start) << 12u;
            out_raw_exact[raw_cnt].len  = static_cast<uint64_t>(ps - start) << 12u;
            ++raw_cnt;
        }
    }

    prep->magic         = kT16DiagBurstPrepMagic;
    prep->num_lanes     = static_cast<uint32_t>(l_sec);
    prep->total_sectors = static_cast<uint32_t>(total_sec);
    prep->active_lanes  = active_lanes;
    prep->output_count  = static_cast<uint32_t>(out_cnt);
    prep->max_kc        = max_kc;
    prep->shard_bytes   = shard_bytes;
    prep->output_bytes  = out_bytes_sum;

    *out_raw_exact_count = raw_cnt;
    *out_output_count    = out_cnt;
    return LYNX_SUCCESS;
}

namespace {

bool calc_burst_worker_stride(uint32_t max_kc, size_t* out_stride) noexcept {
    // Base per-worker scratch (kc <= 1):
    //   B_buf:  16 * 16 * 4096 = 1,048,576 B
    //   X_buf:  16 * 16 * 4096 = 1,048,576 B
    //   5 x 64 KiB (b0, gb0, rhs, z0/Rs, gz0/gRs) = 327,680 B
    //   2 x 4 KiB (tmp4k_a, tmp4k_b) = 8,192 B
    //   M_surv [16 * 64] + V_row [64] = 1,152 B
    size_t base = 1048576u + 1048576u + 5u * 65536u + 2u * 4096u + 1152u;
    if (max_kc >= 2u) {
        const size_t dim = static_cast<size_t>(16u * max_kc);
        const size_t dim_sq = dim * dim;
        // invP (dim^2) + poly_ws (3*dim^2 + 2*dim) + B0 (dim*4096) + Vpow (16*dim*4096) + ptrs (2*dim*8)
        size_t extra = 0u, b0_b = 0u, vp_b = 0u, pt_b = 0u;
        if (!checked_mul_sz(dim_sq, 4u, &extra) ||
            !checked_add_sz(extra, 2u * dim, &extra) ||
            !checked_align64_sz(extra, &extra) ||
            !checked_mul_sz(dim, 4096u, &b0_b) ||
            !checked_mul_sz(b0_b, 16u, &vp_b) ||
            !checked_mul_sz(dim, 2u * sizeof(uint8_t*), &pt_b) ||
            !checked_align64_sz(pt_b, &pt_b) ||
            !checked_add_sz(base, extra, &base) ||
            !checked_add_sz(base, b0_b, &base) ||
            !checked_add_sz(base, vp_b, &base) ||
            !checked_add_sz(base, pt_b, &base)) {
            return false;
        }
    }
    return checked_align64_sz(base, out_stride);
}

struct BurstExecWsLayout {
    size_t sec_in_off;
    size_t sec_out_off;
    size_t slot_meta_off;
    size_t status_off;
    size_t workers_off;
    size_t worker_stride;
    uint32_t eff_workers;
    size_t asm_off;
    size_t min_no_asm_bytes;
};

bool compute_burst_exec_layout(
    const T16DiagPreparedBurstPlan* prep,
    size_t                          exact_count,
    uint32_t                        workers,
    BurstExecWsLayout*              out) noexcept {
    const size_t total_cells = static_cast<size_t>(kT16N) * prep->total_sectors;
    size_t sec_in_b = 0u, sec_out_b = 0u, meta_b = 0u, w_stride = 0u;
    if (!checked_mul_sz(total_cells, sizeof(const uint8_t*), &sec_in_b) ||
        !checked_align64_sz(sec_in_b, &sec_in_b) ||
        !checked_mul_sz(total_cells, sizeof(uint8_t*), &sec_out_b) ||
        !checked_align64_sz(sec_out_b, &sec_out_b) ||
        !checked_mul_sz(exact_count, 2u * sizeof(size_t), &meta_b) ||
        !checked_align64_sz(meta_b, &meta_b) ||
        !calc_burst_worker_stride(prep->max_kc, &w_stride)) {
        return false;
    }
    const uint32_t max_par = (prep->num_lanes > 0u) ? prep->num_lanes : 1u;
    const uint32_t eff_w   = (workers == 0u) ? 1u : ((workers < max_par) ? workers : max_par);
    size_t status_b = 0u, pool_b = 0u;
    if (!checked_mul_sz(eff_w, 64u, &status_b) ||
        !checked_mul_sz(eff_w, w_stride, &pool_b)) {
        return false;
    }

    size_t off = 0u;
    BurstExecWsLayout lay{};
    lay.sec_in_off = off;
    if (!checked_add_sz(off, sec_in_b, &off)) return false;
    lay.sec_out_off = off;
    if (!checked_add_sz(off, sec_out_b, &off)) return false;
    lay.slot_meta_off = off;
    if (!checked_add_sz(off, meta_b, &off)) return false;
    lay.status_off = off;
    if (!checked_add_sz(off, status_b, &off)) return false;
    lay.workers_off = off;
    if (!checked_add_sz(off, pool_b, &off)) return false;
    lay.asm_off          = off;
    lay.min_no_asm_bytes = off;
    lay.worker_stride    = w_stride;
    lay.eff_workers      = eff_w;
    *out = lay;
    return true;
}

LYNX_NOINLINE LynxResult solve_diag_lane_u(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const T16DiagPreparedBurstPlan&   prep,
    const T16DiagLanePlan&            lp,
    uint32_t                          u_lane,
    const uint8_t* const*             sec_in,
    uint8_t* const*                   sec_out,
    uint8_t*                          w_ws) noexcept {
    if (lp.active == 0u) {
        return LYNX_SUCCESS;
    }

    const size_t total_sec = prep.total_sectors;
    const size_t l_sec     = prep.num_lanes;
    size_t ps_ab[5][16];
    for (uint32_t a = 0u; a < 5u; ++a) {
        const size_t delta = (static_cast<size_t>(a) * l_sec) / 5u;
        const size_t pu    = (u_lane + delta >= l_sec) ? (u_lane + delta - l_sec) : (u_lane + delta);
        for (uint32_t b = 0u; b < kT16Alpha; ++b) {
            ps_ab[a][b] = b * l_sec + pu;
        }
    }

    uint8_t* cursor  = w_ws;
    uint8_t* B_buf   = cursor; cursor += 1048576u; // [16][16][4096]
    uint8_t* X_buf   = cursor; cursor += 1048576u; // [16][16][4096]
    uint8_t* b0_buf  = cursor; cursor += 65536u;
    uint8_t* gb0_buf = cursor; cursor += 65536u;
    uint8_t* rhs_buf = cursor; cursor += 65536u;
    uint8_t* z0_buf  = cursor; cursor += 65536u;
    uint8_t* gz0_buf = cursor; cursor += 65536u;
    uint8_t* tmp4k_a = cursor; cursor += 4096u;
    uint8_t* tmp4k_b = cursor; cursor += 4096u;
    uint8_t* M_surv  = cursor; cursor += 1024u; // [16 * 64]
    uint8_t* V_row   = cursor; cursor += 128u;  // [64]
    uint8_t* kc_ws   = cursor;

    const uint32_t d = lp.d;
    int8_t miss_idx[5][16];
    memset(miss_idx, -1, sizeof(miss_idx));
    for (uint32_t j = 0u; j < d; ++j) {
        miss_idx[lp.amiss_a[j]][lp.amiss_b[j]] = static_cast<int8_t>(j);
    }

    if (d > 0u) {
        // List surviving data diagonals (64 - d columns) once across all t = 0..15.
        uint8_t surv_a[64];
        uint8_t surv_b[64];
        uint32_t n_surv = 0u;
        for (uint32_t a = 1u; a <= 4u; ++a) {
            for (uint32_t b = 0u; b < kT16Alpha; ++b) {
                if (((lp.miss_b_mask[a] >> b) & 1u) == 0u) {
                    surv_a[n_surv] = static_cast<uint8_t>(a);
                    surv_b[n_surv] = static_cast<uint8_t>(b);
                    ++n_surv;
                }
            }
        }
        for (uint32_t ri = 0u; ri < d; ++ri) {
            const uint32_t s = lp.R_s[ri];
            for (uint32_t col = 0u; col < n_surv; ++col) {
                M_surv[ri * n_surv + col] = plan.V[s ^ surv_b[col]][16u * surv_a[col]];
            }
        }

        // Step 1: Evaluate RHS B[ri][t] (ri = 0..d-1, t = 0..15) and X^0 = W * B.
        const uint8_t* surv_ptrs[64];
        uint8_t*       B_ptrs_t[16];
        const uint8_t* B_ro_t[16];
        uint8_t*       X_ptrs_t[16];

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            for (uint32_t ri = 0u; ri < d; ++ri) {
                uint8_t* bp = B_buf + (static_cast<size_t>(ri) * 16u + t) * 4096u;
                B_ptrs_t[ri] = bp;
                B_ro_t[ri]   = bp;
            }
            for (uint32_t j = 0u; j < d; ++j) {
                X_ptrs_t[j] = X_buf + (static_cast<size_t>(j) * 16u + t) * 4096u;
            }

            if (n_surv > 0u) {
                for (uint32_t col = 0u; col < n_surv; ++col) {
                    const uint32_t a  = surv_a[col];
                    const uint32_t b  = surv_b[col];
                    const uint32_t nd = bank_grp_to_ext(a, t ^ b);
                    const uint8_t* sp = sec_in[static_cast<size_t>(nd) * total_sec + ps_ab[a][b]];
                    if (sp == nullptr) return LYNX_BAD_SLICE;
                    surv_ptrs[col] = sp;
                }
                kt.gf8_matvec(M_surv, d, n_surv, surv_ptrs, B_ptrs_t, 4096u, false);
            } else {
                for (uint32_t ri = 0u; ri < d; ++ri) {
                    memset(B_ptrs_t[ri], 0, 4096u);
                }
            }

            for (uint32_t ri = 0u; ri < d; ++ri) {
                const uint32_t s = lp.R_s[ri];
                const uint32_t p_nd = bank_grp_to_ext(0u, t ^ s);
                const uint8_t* par_t = sec_in[static_cast<size_t>(p_nd) * total_sec + ps_ab[0][s]];
                if (par_t == nullptr) return LYNX_BAD_SLICE;
                kt.xor_acc(B_ptrs_t[ri], par_t, 4096u);

                // Sum surviving banks a in 0..4 at slot s, shifted plane (t ^ s), multiply by gamma!
                const uint32_t t_sh = t ^ s;
                const uint8_t* xsrcs[5];
                uint32_t xcnt = 0u;
                for (uint32_t a = 0u; a < 5u; ++a) {
                    if (((lp.miss_b_mask[a] >> s) & 1u) == 0u) {
                        const uint32_t nd_a = bank_grp_to_ext(a, t_sh ^ s); // (t ^ s) ^ s == t!
                        const uint8_t* sp_a = sec_in[static_cast<size_t>(nd_a) * total_sec + ps_ab[a][s]];
                        if (sp_a == nullptr) return LYNX_BAD_SLICE;
                        xsrcs[xcnt++] = sp_a;
                    }
                }
                if (xcnt > 0u) {
                    kt.xor_multi_region(tmp4k_a, xsrcs, xcnt, 4096u, false);
                    kt.e16_mul_gamma_aos(tmp4k_a, tmp4k_b, 4096u);
                    kt.xor_acc(B_ptrs_t[ri], tmp4k_b, 4096u);
                }
            }

            kt.gf8_matvec(lp.W, d, d, B_ro_t, X_ptrs_t, 4096u, false);
        }

        // Step 2: Apply coupled parity correction (kc == 1 Rank-1 fastpath or kc >= 2 universal).
        if (lp.kc == 1u) {
            const uint32_t r0 = lp.r0;
            const uint32_t c0 = lp.c0;
            const uint8_t  q  = lp.q;

            uint32_t c_js[4];
            uint32_t c_jcnt = 0u;
            for (uint32_t j = 0u; j < d; ++j) {
                if (lp.amiss_b[j] == c0) {
                    c_js[c_jcnt++] = j;
                }
            }

            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const uint8_t* srcs[4];
                for (uint32_t i = 0u; i < c_jcnt; ++i) {
                    srcs[i] = X_buf + (static_cast<size_t>(c_js[i]) * 16u + t) * 4096u;
                }
                kt.xor_multi_region(b0_buf + static_cast<size_t>(t) * 4096u, srcs, c_jcnt, 4096u, false);
            }

            // rhs[t] = b0[t] ^ (q * gamma * b0[t ^ c0])
            memcpy(rhs_buf, b0_buf, 65536u);
            if (q != 0u) {
                kt.e16_mul_gamma_aos(b0_buf, gb0_buf, 65536u);
                for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                    kt.gf8_muladd(
                        rhs_buf + static_cast<size_t>(t) * 4096u,
                        gb0_buf + static_cast<size_t>(t ^ c0) * 4096u,
                        q,
                        4096u);
                }
            }

            // z0_buf = alpha * rhs_buf via 15-step gamma-power Horner over contiguous 64 KiB!
            uint8_t* cur = gb0_buf;
            uint8_t* nxt = z0_buf;
            if (lp.alpha_gamma[15] == 0u) {
                memset(cur, 0, 65536u);
            } else {
                kt.gf8_mul(cur, rhs_buf, lp.alpha_gamma[15], 65536u);
            }
            for (int k = 14; k >= 0; --k) {
                kt.e16_mul_gamma_aos(cur, nxt, 65536u);
                const uint8_t ck = lp.alpha_gamma[k];
                if (ck == 1u) {
                    kt.xor_acc(nxt, rhs_buf, 65536u);
                } else if (ck != 0u) {
                    kt.gf8_muladd(nxt, rhs_buf, ck, 65536u);
                }
                uint8_t* sw = cur;
                cur = nxt;
                nxt = sw;
            }
            // After 15 swaps, cur == z0_buf!
            kt.e16_mul_gamma_aos(z0_buf, gz0_buf, 65536u);

            for (uint32_t j = 0u; j < d; ++j) {
                const uint8_t uj = lp.W[j * d + r0];
                if (uj == 0u) continue;
                for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                    uint8_t* x_jt = X_buf + (static_cast<size_t>(j) * 16u + t) * 4096u;
                    const uint8_t* gz_tc = gz0_buf + static_cast<size_t>(t ^ c0) * 4096u;
                    if (uj == 1u) {
                        kt.xor_acc(x_jt, gz_tc, 4096u);
                    } else {
                        kt.gf8_muladd(x_jt, gz_tc, uj, 4096u);
                    }
                }
            }
        } else if (lp.kc >= 2u) {
            const uint32_t kc = lp.kc;
            const uint32_t dim = 16u * kc;
            const size_t dim_sq = static_cast<size_t>(dim) * dim;
            size_t poly_block_b = 0u;
            (void)checked_align64_sz(4u * dim_sq + 2u * dim, &poly_block_b);
            size_t ptr_block_b = 0u;
            (void)checked_align64_sz(2u * dim * sizeof(uint8_t*), &ptr_block_b);

            uint8_t* invP     = kc_ws;
            uint8_t* poly_tmp = kc_ws + dim_sq;
            uint8_t* ptr_mem  = kc_ws + poly_block_b;
            uint8_t* B0_buf   = ptr_mem + ptr_block_b;
            uint8_t* Vpow_buf = B0_buf + static_cast<size_t>(dim) * 4096u;

            if (!build_kc_poly_inv(kc, lp.Q, lp.R_s, lp.crows, invP, poly_tmp)) {
                return LYNX_INTERNAL_ERROR;
            }

            const uint8_t** b0_ptrs = start_pod_cptr(ptr_mem, dim);
            uint8_t**       v0_ptrs = start_pod_ptr(ptr_mem + dim * sizeof(const uint8_t*), dim);

            for (uint32_t li = 0u; li < kc; ++li) {
                const uint32_t cl = lp.R_s[lp.crows[li]];
                uint32_t js[4];
                uint32_t jcnt = 0u;
                for (uint32_t j = 0u; j < d; ++j) {
                    if (lp.amiss_b[j] == cl) js[jcnt++] = j;
                }
                for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                    uint8_t* dst_b0 = B0_buf + static_cast<size_t>(li * 16u + t) * 4096u;
                    const uint8_t* srcs[4];
                    for (uint32_t i = 0u; i < jcnt; ++i) {
                        srcs[i] = X_buf + (static_cast<size_t>(js[i]) * 16u + t) * 4096u;
                    }
                    kt.xor_multi_region(dst_b0, srcs, jcnt, 4096u, false);
                    b0_ptrs[li * 16u + t] = dst_b0;
                    v0_ptrs[li * 16u + t] = Vpow_buf + static_cast<size_t>(li * 16u + t) * 4096u;
                }
            }

            const size_t step_stride = static_cast<size_t>(dim) * 4096u;
            kt.gf8_matvec(invP, dim, dim, b0_ptrs, v0_ptrs, 4096u, false);

            for (uint32_t k = 1u; k <= 15u; ++k) {
                const uint8_t* prev_v = Vpow_buf + static_cast<size_t>(k - 1u) * step_stride;
                uint8_t*       cur_v  = Vpow_buf + static_cast<size_t>(k) * step_stride;
                memset(cur_v, 0, step_stride);
                for (uint32_t li = 0u; li < kc; ++li) {
                    for (uint32_t mi = 0u; mi < kc; ++mi) {
                        const uint8_t q = lp.Q[li * 16u + mi];
                        if (q == 0u) continue;
                        const uint32_t cm = lp.R_s[lp.crows[mi]];
                        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                            uint8_t* dst_lt = cur_v + static_cast<size_t>(li * 16u + t) * 4096u;
                            const uint8_t* src_mt = prev_v + static_cast<size_t>(mi * 16u + (t ^ cm)) * 4096u;
                            if (q == 1u) {
                                kt.xor_acc(dst_lt, src_mt, 4096u);
                            } else {
                                kt.gf8_muladd(dst_lt, src_mt, q, 4096u);
                            }
                        }
                    }
                }
            }

            // Fold V[13..15] into W[0..2] in-place inside Vpow_buf[0..2], then Horner into B0_buf!
            uint8_t* V0  = Vpow_buf;
            uint8_t* V1  = Vpow_buf + 1u * step_stride;
            uint8_t* V2  = Vpow_buf + 2u * step_stride;
            const uint8_t* V13 = Vpow_buf + 13u * step_stride;
            const uint8_t* V14 = Vpow_buf + 14u * step_stride;
            const uint8_t* V15 = Vpow_buf + 15u * step_stride;
            kt.xor_acc(V0, V13, step_stride);
            kt.xor_acc(V0, V14, step_stride);
            kt.xor_acc(V1, V14, step_stride);
            kt.xor_acc(V1, V15, step_stride);
            kt.xor_acc(V2, V15, step_stride);

            // Z starts at V15 (copy into B0_buf; use Vpow_buf[15] as scratch ping-pong -> after 15 swaps lands in Vpow_buf[15]!).
            uint8_t* cur_z = B0_buf;
            uint8_t* nxt_z = Vpow_buf + 15u * step_stride;
            memcpy(cur_z, V15, step_stride);
            for (int k = 14; k >= 0; --k) {
                kt.e16_mul_gamma_aos(cur_z, nxt_z, step_stride);
                kt.xor_acc(nxt_z, Vpow_buf + static_cast<size_t>(k) * step_stride, step_stride);
                uint8_t* sw = cur_z;
                cur_z = nxt_z;
                nxt_z = sw;
            }
            // cur_z == Vpow_buf[15]; multiply by gamma into B0_buf!
            kt.e16_mul_gamma_aos(cur_z, B0_buf, step_stride);

            for (uint32_t j = 0u; j < d; ++j) {
                for (uint32_t mi = 0u; mi < kc; ++mi) {
                    const uint8_t uj = lp.W[j * d + lp.crows[mi]];
                    if (uj == 0u) continue;
                    const uint32_t cm = lp.R_s[lp.crows[mi]];
                    for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                        uint8_t* x_jt = X_buf + (static_cast<size_t>(j) * 16u + t) * 4096u;
                        const uint8_t* gz_mt = B0_buf + static_cast<size_t>(mi * 16u + (t ^ cm)) * 4096u;
                        if (uj == 1u) {
                            kt.xor_acc(x_jt, gz_mt, 4096u);
                        } else {
                            kt.gf8_muladd(x_jt, gz_mt, uj, 4096u);
                        }
                    }
                }
            }
        }

        // Write wanted recovered data sectors to caller outputs!
        for (uint32_t j = 0u; j < d; ++j) {
            const uint32_t a  = lp.amiss_a[j];
            const uint32_t b  = lp.amiss_b[j];
            const size_t   ps = ps_ab[a][b];
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const uint32_t nd = bank_grp_to_ext(a, t ^ b);
                uint8_t* dst = sec_out[static_cast<size_t>(nd) * total_sec + ps];
                if (dst != nullptr) {
                    memcpy(dst, X_buf + (static_cast<size_t>(j) * 16u + t) * 4096u, 4096u);
                }
            }
        }
    }

    // Step 3: Reconstruct any wanted missing parity diagonals s in lp.p_miss_wanted[].
    for (uint32_t pi = 0u; pi < lp.p_miss_wanted_cnt; ++pi) {
        const uint32_t s = lp.p_miss_wanted[pi];
        uint32_t col = 0u;
        for (uint32_t a = 1u; a <= 4u; ++a) {
            for (uint32_t b = 0u; b < kT16Alpha; ++b) {
                V_row[col++] = plan.V[s ^ b][16u * a];
            }
        }

        const uint8_t* data_ptrs[64];
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            col = 0u;
            for (uint32_t a = 1u; a <= 4u; ++a) {
                for (uint32_t b = 0u; b < kT16Alpha; ++b) {
                    const int8_t mj = miss_idx[a][b];
                    if (mj >= 0) {
                        data_ptrs[col++] = X_buf + (static_cast<size_t>(mj) * 16u + t) * 4096u;
                    } else {
                        const uint32_t nd = bank_grp_to_ext(a, t ^ b);
                        const uint8_t* sp = sec_in[static_cast<size_t>(nd) * total_sec + ps_ab[a][b]];
                        if (sp == nullptr) return LYNX_BAD_SLICE;
                        data_ptrs[col++] = sp;
                    }
                }
            }
            uint8_t* rs_t = z0_buf + static_cast<size_t>(t) * 4096u;
            kt.gf8_lincomb(rs_t, data_ptrs, V_row, 64u, 4096u, false);

            // Coupled data sum at slot s, shifted plane t_sh = (t ^ s):
            const uint32_t t_sh = t ^ s;
            const uint8_t* d4[4];
            for (uint32_t a = 1u; a <= 4u; ++a) {
                const int8_t mj = miss_idx[a][s];
                if (mj >= 0) {
                    d4[a - 1u] = X_buf + (static_cast<size_t>(mj) * 16u + t_sh) * 4096u;
                } else {
                    const uint32_t nd = bank_grp_to_ext(a, t); // (t ^ s) ^ s == t
                    const uint8_t* sp = sec_in[static_cast<size_t>(nd) * total_sec + ps_ab[a][s]];
                    if (sp == nullptr) return LYNX_BAD_SLICE;
                    d4[a - 1u] = sp;
                }
            }
            kt.xor_multi_region(tmp4k_a, d4, 4u, 4096u, false);
            kt.e16_mul_gamma_aos(tmp4k_a, tmp4k_b, 4096u);
            kt.xor_acc(rs_t, tmp4k_b, 4096u);
        }

        // P_s(t) = z^{-2} * (R_s(t) ^ gamma * R_s(t ^ s)) (exact for both s == 0 and s != 0!).
        kt.e16_mul_gamma_aos(z0_buf, gz0_buf, 65536u);
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            kt.xor_diff(
                z0_buf + static_cast<size_t>(t) * 4096u,
                gz0_buf + static_cast<size_t>(t ^ s) * 4096u,
                b0_buf + static_cast<size_t>(t) * 4096u,
                4096u);
        }
        kt.e16_mul_z_inv_aos(b0_buf, gb0_buf, 65536u);
        kt.e16_mul_z_inv_aos(gb0_buf, rhs_buf, 65536u);

        const size_t ps0 = ps_ab[0][s];
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const uint32_t nd = bank_grp_to_ext(0u, t ^ s);
            uint8_t* dst = sec_out[static_cast<size_t>(nd) * total_sec + ps0];
            if (dst != nullptr) {
                memcpy(dst, rhs_buf + static_cast<size_t>(t) * 4096u, 4096u);
            }
        }
    }

    return LYNX_SUCCESS;
}

struct alignas(64) BurstWorkerStatus {
    LynxResult rc;
    uint8_t    pad[60];
};

struct BurstMtTaskCtx {
    const FlatT16Plan*                plan;
    const lynx_internal::KernelTable* kt;
    const T16DiagPreparedBurstPlan*   prep;
    const T16DiagLanePlan*            lanes;
    const uint8_t* const*             sec_in;
    uint8_t* const*                   sec_out;
    uint8_t*                          workers_base;
    size_t                            worker_stride;
    uint32_t                          eff_workers;
    BurstWorkerStatus*                status;
    uint32_t                          bad_worker;
};

void LYNX_CALL diag_burst_mt_task(
    void*    arg,
    uint32_t worker,
    size_t   begin,
    size_t   end) noexcept {
    auto* ctx = static_cast<BurstMtTaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    uint8_t* w_ws = ctx->workers_base + static_cast<size_t>(worker) * ctx->worker_stride;
    for (size_t u = begin; u < end; ++u) {
        if (ctx->status[worker].rc != LYNX_SUCCESS) {
            break;
        }
        const LynxResult rc = solve_diag_lane_u(
            *ctx->plan, *ctx->kt, *ctx->prep, ctx->lanes[u],
            static_cast<uint32_t>(u), ctx->sec_in, ctx->sec_out, w_ws);
        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].rc = rc;
            break;
        }
    }
}

} // namespace

LynxResult t16_diag_burst_exec_workspace_bytes(
    uint64_t    shard_bytes,
    const void* prep_raw,
    size_t      prep_bytes,
    size_t      exact_count,
    uint32_t    workers,
    size_t*     out_ws_bytes) noexcept {
    if (prep_raw == nullptr || out_ws_bytes == nullptr ||
        prep_bytes < align64_const(sizeof(T16DiagPreparedBurstPlan))) {
        return LYNX_INVALID_ARGUMENT;
    }
    const auto* prep = static_cast<const T16DiagPreparedBurstPlan*>(prep_raw);
    if (prep->magic != kT16DiagBurstPrepMagic || prep->shard_bytes != shard_bytes) {
        return LYNX_INVALID_ARGUMENT;
    }
    BurstExecWsLayout lay{};
    if (!compute_burst_exec_layout(prep, exact_count, workers, &lay)) {
        return LYNX_OVERFLOW;
    }
    *out_ws_bytes = lay.min_no_asm_bytes;
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult t16_diag_execute_burst_repair_mt(
    const FlatT16Plan&                        plan,
    const lynx_internal::KernelTable&         kt,
    const void*                               prep_raw,
    size_t                                    prep_bytes,
    const lynx_internal::io::CoalesceOutputs* co_view,
    const lynx_ro_t*                          in_ro,
    size_t                                    in_count,
    const lynx_range_t*                       outputs,
    size_t                                    output_count,
    uint8_t* const*                           out_ptrs,
    const lynx_exec_t*                        exec,
    void*                                     ws,
    size_t                                    ws_bytes) noexcept {
    if (prep_raw == nullptr || co_view == nullptr || outputs == nullptr || out_ptrs == nullptr ||
        prep_bytes < align64_const(sizeof(T16DiagPreparedBurstPlan))) {
        return LYNX_INVALID_ARGUMENT;
    }
    const auto* prep = static_cast<const T16DiagPreparedBurstPlan*>(prep_raw);
    size_t need_prep_b = 0u;
    if (prep->magic != kT16DiagBurstPrepMagic ||
        !checked_mul_sz(prep->num_lanes, sizeof(T16DiagLanePlan), &need_prep_b) ||
        !checked_add_sz(align64_const(sizeof(T16DiagPreparedBurstPlan)), need_prep_b, &need_prep_b) ||
        prep_bytes < need_prep_b ||
        output_count != prep->output_count) {
        return LYNX_INVALID_ARGUMENT;
    }

    const uint32_t req_workers = (exec != nullptr && exec->workers > 0u) ? exec->workers : 1u;
    if (req_workers > 1u && (exec == nullptr || exec->parallel_for == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }

    BurstExecWsLayout lay{};
    if (!compute_burst_exec_layout(prep, co_view->exact_count, req_workers, &lay)) {
        return LYNX_OVERFLOW;
    }
    if (ws == nullptr || ws_bytes < lay.min_no_asm_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(ws);
    const size_t total_sec   = prep->total_sectors;
    const size_t total_cells = static_cast<size_t>(kT16N) * total_sec;

    const uint8_t** sec_in  = start_pod_cptr(ws_u8 + lay.sec_in_off, total_cells);
    uint8_t**       sec_out = start_pod_ptr(ws_u8 + lay.sec_out_off, total_cells);
    for (size_t i = 0u; i < total_cells; ++i) {
        sec_in[i]  = nullptr;
        sec_out[i] = nullptr;
    }

    // 1. Bind exact helper slices (assembling multi-piece / LYNX_ZERO slots in asm tail if needed).
    size_t* slot_counts = start_pod_sz(ws_u8 + lay.slot_meta_off, 2u * co_view->exact_count);
    size_t* slot_first  = slot_counts + co_view->exact_count;
    for (size_t e = 0u; e < co_view->exact_count; ++e) {
        slot_counts[e] = 0u;
        slot_first[e]  = SIZE_MAX;
    }
    for (size_t m = 0u; m < co_view->map_count; ++m) {
        const size_t sl = co_view->map[m].slot;
        if (sl >= co_view->exact_count) {
            return LYNX_BAD_SLICE;
        }
        if (slot_counts[sl] == 0u) {
            slot_first[sl] = m;
        }
        slot_counts[sl] += 1u;
    }

    size_t asm_cursor = lay.asm_off;
    for (size_t e = 0u; e < co_view->exact_count; ++e) {
        const lynx_range_t& er = co_view->exact[e];
        if (er.role != LYNX_STORED || er.node >= kT16N || er.len == 0u ||
            (er.off & 4095ULL) != 0ULL || (er.len & 4095ULL) != 0ULL ||
            er.off > prep->shard_bytes || er.len > prep->shard_bytes - er.off) {
            return LYNX_BAD_SLICE;
        }
        const size_t cnt = slot_counts[e];
        if (cnt == 0u) {
            return LYNX_BAD_SLICE;
        }

        const uint8_t* exact_ptr = nullptr;
        if (cnt == 1u && co_view->map[slot_first[e]].buffer != LYNX_ZERO) {
            const lynx_piece_t& mp = co_view->map[slot_first[e]];
            if (mp.slot_off != 0u || mp.len != er.len || mp.buffer >= in_count) {
                return LYNX_BAD_SLICE;
            }
            const lynx_ro_t& sb = in_ro[mp.buffer];
            if (sb.data == nullptr || mp.buffer_off > sb.bytes || mp.len > sb.bytes - mp.buffer_off) {
                return LYNX_BAD_SLICE;
            }
            exact_ptr = static_cast<const uint8_t*>(sb.data) + static_cast<size_t>(mp.buffer_off);
        } else {
            size_t need_a = 0u;
            if (!checked_align64_sz(static_cast<size_t>(er.len), &need_a) ||
                asm_cursor > ws_bytes || need_a > ws_bytes - asm_cursor) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            uint8_t* dst = start_pod_u8(ws_u8 + asm_cursor, static_cast<size_t>(er.len));
            asm_cursor += need_a;

            uint64_t covered = 0u;
            size_t matched = 0u;
            size_t hint = slot_first[e];
            while (covered < er.len) {
                size_t found = SIZE_MAX;
                if (hint < co_view->map_count &&
                    co_view->map[hint].slot == e &&
                    co_view->map[hint].slot_off == covered) {
                    found = hint;
                    ++hint;
                } else {
                    for (size_t m = slot_first[e]; m < co_view->map_count; ++m) {
                        if (co_view->map[m].slot == e && co_view->map[m].slot_off == covered) {
                            found = m;
                            hint = m + 1u;
                            break;
                        }
                    }
                }
                if (found == SIZE_MAX) return LYNX_BAD_SLICE;
                const lynx_piece_t& mp = co_view->map[found];
                if (mp.len == 0u || mp.len > er.len - covered) return LYNX_BAD_SLICE;
                if (mp.buffer == LYNX_ZERO) {
                    memset(dst + static_cast<size_t>(covered), 0, static_cast<size_t>(mp.len));
                } else {
                    if (mp.buffer >= in_count) return LYNX_BAD_SLICE;
                    const lynx_ro_t& sb = in_ro[mp.buffer];
                    if (sb.data == nullptr || mp.buffer_off > sb.bytes || mp.len > sb.bytes - mp.buffer_off) {
                        return LYNX_BAD_SLICE;
                    }
                    memcpy(dst + static_cast<size_t>(covered),
                           static_cast<const uint8_t*>(sb.data) + static_cast<size_t>(mp.buffer_off),
                           static_cast<size_t>(mp.len));
                }
                covered += mp.len;
                ++matched;
            }
            if (matched != cnt) return LYNX_BAD_SLICE;
            exact_ptr = dst;
        }

        const size_t ps_lo = static_cast<size_t>(er.off >> 12u);
        const size_t ps_cnt = static_cast<size_t>(er.len >> 12u);
        const uint8_t** row = sec_in + static_cast<size_t>(er.node) * total_sec;
        for (size_t k = 0u; k < ps_cnt; ++k) {
            if (row[ps_lo + k] != nullptr) {
                return LYNX_BAD_SLICE;
            }
            row[ps_lo + k] = exact_ptr + (k << 12u);
        }
    }

    // 2. Bind output extents to sec_out[node * total_sec + ps].
    for (size_t o = 0u; o < output_count; ++o) {
        const lynx_range_t& orng = outputs[o];
        if (orng.role != LYNX_STORED || orng.node >= kT16N || orng.len == 0u ||
            (orng.off & 4095ULL) != 0ULL || (orng.len & 4095ULL) != 0ULL ||
            orng.off > prep->shard_bytes || orng.len > prep->shard_bytes - orng.off ||
            out_ptrs[o] == nullptr) {
            return LYNX_BAD_SLICE;
        }
        const size_t ps_lo  = static_cast<size_t>(orng.off >> 12u);
        const size_t ps_cnt = static_cast<size_t>(orng.len >> 12u);
        uint8_t** row = sec_out + static_cast<size_t>(orng.node) * total_sec;
        for (size_t k = 0u; k < ps_cnt; ++k) {
            row[ps_lo + k] = out_ptrs[o] + (k << 12u);
        }
    }

    const T16DiagLanePlan* lanes = get_const_lanes(prep);
    if (lay.eff_workers <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
        uint8_t* w0 = ws_u8 + lay.workers_off;
        for (uint32_t u = 0u; u < prep->num_lanes; ++u) {
            const LynxResult rc = solve_diag_lane_u(plan, kt, *prep, lanes[u], u, sec_in, sec_out, w0);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
        }
        return LYNX_SUCCESS;
    }

    auto* status = static_cast<BurstWorkerStatus*>(
        memmove(ws_u8 + lay.status_off, ws_u8 + lay.status_off, lay.eff_workers * sizeof(BurstWorkerStatus)));
    for (uint32_t w = 0u; w < lay.eff_workers; ++w) {
        status[w].rc = LYNX_SUCCESS;
    }
    BurstMtTaskCtx ctx{
        &plan, &kt, prep, lanes, sec_in, sec_out,
        ws_u8 + lay.workers_off, lay.worker_stride, lay.eff_workers, status, 0u
    };
    exec->parallel_for(exec->ctx, lay.eff_workers, prep->num_lanes, &diag_burst_mt_task, &ctx);
    if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t w = 0u; w < lay.eff_workers; ++w) {
        if (status[w].rc != LYNX_SUCCESS) {
            return status[w].rc;
        }
    }
    return LYNX_SUCCESS;
}

} // namespace detail
} // namespace cyclic
} // namespace lynx
