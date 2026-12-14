// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1/Cycle-1 7-ISA SIMD Backend for Profiles 211 (F2_255), 212 (F2_257),
// and 213 (F2_4369), featuring:
//   - Exact 5,683-mul Rader-Zeta Short-Karatsuba 257-point DFT over GF(2^16)
//     (public `dft257_gf16_strip_simd` contract preserved verbatim);
//   - Split-(lo, hi) pure-GF(2^8) 3-way Karatsuba 4-block lower-triangular
//     256x256 Rader-Zeta DFT-257 (43% less workspace, 3-5x faster, 0 <128B cliff),
//     primitive-only Good-Thomas 2D/3D DFTs, split-(lo, hi) DFT-17 & spectral
//     solves, hoisted LUT Frobenius inverses, 2-range contiguous shift-XOR &
//     1x-read j-outer batched syndrome accumulation, 273-edge CRT spanning-tree
//     Phi_4369 reduction & O(1)-XOR CRT zero-checks, fused p255_tb_inv*R255
//     repair, and flipped dst-outer p=257 repair — all inside frozen +0 B ws!
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC):
// all bulk GF(2^8), GF(2^16), and XOR operations route through frozen KernelTable.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_simd_internal.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

namespace {

static constexpr size_t kDft257WorkStrips      = 897u; // Public API legacy sizing
static constexpr size_t kDft257SplitWorkStrips = 513u; // 4 * 128 + 1 (split lo/hi LowerTri256)
static constexpr size_t kF2RepairChunk255      = 256u;
static constexpr size_t kF2RepairChunk4369     = 64u;
static constexpr uint32_t kXorBatchMax         = 16u;

// 4-block lower-triangular 256x256 Toeplitz sizes: 64*64 + 64*128 + 64*192 + 64*256 = 40,960 B.
static constexpr size_t kLt256BlkOff[4] = {0u, 4096u, 12288u, 24576u};
static constexpr size_t kLt256TotalBytes = 40960u;

inline bool bit_test(const uint64_t* words, uint32_t idx) noexcept {
    return ((words[idx >> 6u] >> (idx & 63u)) & uint64_t{1u}) != 0u;
}

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

// Establish C++20 P0593R6 implicit-lifetime `uint16_t[]` array storage inside a caller workspace
// (non-template helper -> 0 COMDAT at -O0; caller guarantees 2-byte+ alignment and valid span).
inline uint16_t* start_u16_array(void* p, size_t count) noexcept {
    return (count > 0u)
               ? static_cast<uint16_t*>(memmove(p, p, count * sizeof(uint16_t)))
               : static_cast<uint16_t*>(p);
}

// Pure portable SWAR bit parity (0 POPCNT instructions; Baseline-TU safe).
inline uint32_t parity64(uint64_t v) noexcept {
    v ^= v >> 32u;
    v ^= v >> 16u;
    v ^= v >> 8u;
    v ^= v >> 4u;
    v ^= v >> 2u;
    v ^= v >> 1u;
    return static_cast<uint32_t>(v & uint64_t{1u});
}

inline void deinterleave_u16_split(const uint8_t* src,
                                   uint8_t*       dst_lo,
                                   uint8_t*       dst_hi,
                                   size_t         half) noexcept {
    for (size_t i = 0u; i < half; ++i) {
        dst_lo[i] = src[2u * i];
        dst_hi[i] = src[2u * i + 1u];
    }
}

inline void interleave_u16_split(const uint8_t* src_lo,
                                 const uint8_t* src_hi,
                                 uint8_t*       dst,
                                 size_t         half) noexcept {
    for (size_t i = 0u; i < half; ++i) {
        dst[2u * i]      = src_lo[i];
        dst[2u * i + 1u] = src_hi[i];
    }
}

constexpr uint8_t f2_gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    uint8_t aa = a;
    uint8_t bb = b;
    for (int i = 0; i < 8; ++i) {
        if ((bb & 1u) != 0u) {
            p = static_cast<uint8_t>(p ^ aa);
        }
        const uint8_t hi = static_cast<uint8_t>(aa & 0x80u);
        aa = static_cast<uint8_t>(aa << 1u);
        if (hi != 0u) {
            aa = static_cast<uint8_t>(aa ^ 0x1Bu);
        }
        bb = static_cast<uint8_t>(bb >> 1u);
    }
    return p;
}

constexpr uint8_t f2_gf8_pow_ce(uint8_t a, uint32_t e) noexcept {
    uint8_t res = 1u;
    uint8_t base = a;
    uint32_t exp = e;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            res = f2_gf8_mul_ce(res, base);
        }
        base = f2_gf8_mul_ce(base, base);
        exp >>= 1u;
    }
    return res;
}

constexpr uint16_t f2_gf16_mul_ce(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = f2_gf8_mul_ce(a0, b0);
    const uint8_t p1 = f2_gf8_mul_ce(a1, b1);
    const uint8_t p2 = f2_gf8_mul_ce(static_cast<uint8_t>(a0 ^ a1),
                                     static_cast<uint8_t>(b0 ^ b1));
    const uint8_t c0 = static_cast<uint8_t>(p0 ^ f2_gf8_mul_ce(kGf16Beta, p1));
    const uint8_t c1 = static_cast<uint8_t>(p2 ^ p0);
    return static_cast<uint16_t>(static_cast<uint16_t>(c0) |
                                 (static_cast<uint16_t>(c1) << 8u));
}

constexpr uint16_t f2_gf16_pow_ce(uint16_t a, uint32_t e) noexcept {
    uint16_t res = 1u;
    uint16_t base = a;
    uint32_t exp = e;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            res = f2_gf16_mul_ce(res, base);
        }
        base = f2_gf16_mul_ce(base, base);
        exp >>= 1u;
    }
    return res;
}

// ============================================================================
// Pure .rodata Constexpr Tables (0 .init_array, 0 runtime setup)
// ============================================================================

struct F2SimdConstTables {
    uint8_t  g17_pow[16];
    uint8_t  g17_inv[16];
    uint16_t g257_pow[256];
    uint16_t g257_inv[256];
    uint8_t  g257_log[257];
    uint8_t  g257_inv_log[257];
    uint16_t canon257_to_k2[256];

    uint8_t  w3;
    uint16_t w257_zeta[256];

    // Exact GF(2^8) squaring, beta*sq, and beta*x LUTs.
    uint8_t  sq8[256];
    uint8_t  x20_sq8[256];
    uint8_t  x20[256];

    // Direct .rodata DFT sub-matrices for primitive-only 2D/3D Good-Thomas DFTs.
    uint8_t  f5_gf8_no0[4u * 5u];
    uint8_t  f5_gf8_in4[5u * 4u];
    uint8_t  f17_gf8_no0[16u * 17u];
    uint8_t  f17_gf8_in16[17u * 16u];

    // Split-(lo, hi) 3-way GF(2^8) Karatsuba matrices for DFT-17 over GF(2^16).
    uint8_t  f17_16_no0_m0[16u * 17u];
    uint8_t  f17_16_no0_m1b[16u * 17u];
    uint8_t  f17_16_no0_m01[16u * 17u];
    uint8_t  f17_16_in16_m0[17u * 16u];
    uint8_t  f17_16_in16_m1b[17u * 16u];
    uint8_t  f17_16_in16_m01[17u * 16u];

    // p=255 CRT permutation & Phi_255 binary reduction matrix R255 (128 x 127).
    uint8_t  prim255_of_bin[255];
    uint8_t  crt255_slot[255];
    uint8_t  rev_crt255_slot[255];
    uint64_t r255_row_lo[128];
    uint64_t r255_row_hi[128];
    uint64_t r255_col_lo[127];
    uint64_t r255_col_hi[127];

    // p=4369 CRT permutation & 273-edge spanning tree for Phi_4369 reduction.
    uint16_t crt4369_edge_par[273];
    uint16_t crt4369_edge_ch[273];
    uint16_t crt4369_edge_u[273];
    uint16_t crt4369_slot[4369];
    uint16_t rev_crt4369_slot[4369];
};

// Separate constexpr struct for the 120 KiB 4-block lower-triangular 256x256
// Rader-Zeta GF(2^8) split matrices (pure .rodata, 0 .init_array!).
struct F2Lt256Tables {
    uint8_t m0[kLt256TotalBytes];
    uint8_t m1b[kLt256TotalBytes];
    uint8_t m01[kLt256TotalBytes];
};

constexpr F2SimdConstTables make_f2_const_tables() noexcept {
    F2SimdConstTables t{};

    uint32_t c17 = 1u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        t.g17_pow[k] = static_cast<uint8_t>(c17);
        c17 = (c17 * 3u) % 17u;
    }
    for (uint32_t m = 0u; m < 16u; ++m) {
        t.g17_inv[m] = t.g17_pow[(16u - m) & 15u];
    }

    uint32_t c257 = 1u;
    for (uint32_t k = 0u; k < 256u; ++k) {
        t.g257_pow[k] = static_cast<uint16_t>(c257);
        t.g257_log[c257] = static_cast<uint8_t>(k);
        t.canon257_to_k2[k] = static_cast<uint16_t>((17u * c257) % 257u);
        c257 = (c257 * 3u) % 257u;
    }
    for (uint32_t m = 0u; m < 256u; ++m) {
        const uint16_t v = t.g257_pow[(256u - m) & 255u];
        t.g257_inv[m] = v;
        t.g257_inv_log[v] = static_cast<uint8_t>(m);
    }

    t.w3 = f2_gf8_pow_ce(kGf8Gamma, 85u);
    const uint8_t w5 = f2_gf8_pow_ce(kGf8Gamma, 51u);
    const uint8_t w17_8 = f2_gf8_pow_ce(kGf8Gamma, 120u);
    const uint16_t w17_16 = f2_gf16_pow_ce(kGf16W4369, 2313u);

    uint8_t w5_p[5] = {};
    w5_p[0] = 1u;
    for (uint32_t i = 1u; i < 5u; ++i) {
        w5_p[i] = f2_gf8_mul_ce(w5_p[i - 1u], w5);
    }
    uint8_t w17_8_p[17] = {};
    uint16_t w17_16_p[17] = {};
    w17_8_p[0]  = 1u;
    w17_16_p[0] = 1u;
    for (uint32_t i = 1u; i < 17u; ++i) {
        w17_8_p[i]  = f2_gf8_mul_ce(w17_8_p[i - 1u], w17_8);
        w17_16_p[i] = f2_gf16_mul_ce(w17_16_p[i - 1u], w17_16);
    }
    uint16_t w257_p[257] = {};
    w257_p[0] = 1u;
    for (uint32_t i = 1u; i < 257u; ++i) {
        w257_p[i] = f2_gf16_mul_ce(w257_p[i - 1u], kGf16W257);
    }

    for (uint32_t m = 0u; m < 256u; ++m) {
        t.w257_zeta[m] = w257_p[t.g257_pow[m]];
    }
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        const uint32_t step = 1u << bit;
        for (uint32_t i = 0u; i < 256u; ++i) {
            if ((i & step) == 0u) {
                t.w257_zeta[i] = static_cast<uint16_t>(t.w257_zeta[i] ^ t.w257_zeta[i | step]);
            }
        }
    }

    for (uint32_t a = 0u; a < 256u; ++a) {
        const uint8_t ua = static_cast<uint8_t>(a);
        const uint8_t s = f2_gf8_mul_ce(ua, ua);
        t.sq8[a] = s;
        t.x20_sq8[a] = f2_gf8_mul_ce(kGf16Beta, s);
        t.x20[a] = f2_gf8_mul_ce(kGf16Beta, ua);
    }

    for (uint32_t k = 1u; k < 5u; ++k) {
        for (uint32_t n = 0u; n < 5u; ++n) {
            t.f5_gf8_no0[(k - 1u) * 5u + n] = w5_p[(k * n) % 5u];
        }
    }
    for (uint32_t k = 0u; k < 5u; ++k) {
        for (uint32_t n = 1u; n < 5u; ++n) {
            t.f5_gf8_in4[k * 4u + (n - 1u)] = w5_p[(k * n) % 5u];
        }
    }
    for (uint32_t k = 1u; k < 17u; ++k) {
        for (uint32_t n = 0u; n < 17u; ++n) {
            const uint32_t idx = (k - 1u) * 17u + n;
            const uint32_t e = (k * n) % 17u;
            t.f17_gf8_no0[idx] = w17_8_p[e];
            const uint16_t v16 = w17_16_p[e];
            const uint8_t v0 = static_cast<uint8_t>(v16 & 0xFFu);
            const uint8_t v1 = static_cast<uint8_t>(v16 >> 8u);
            t.f17_16_no0_m0[idx]  = v0;
            t.f17_16_no0_m1b[idx] = t.x20[v1];
            t.f17_16_no0_m01[idx] = static_cast<uint8_t>(v0 ^ v1);
        }
    }
    for (uint32_t k = 0u; k < 17u; ++k) {
        for (uint32_t n = 1u; n < 17u; ++n) {
            const uint32_t idx = k * 16u + (n - 1u);
            const uint32_t e = (k * n) % 17u;
            t.f17_gf8_in16[idx] = w17_8_p[e];
            const uint16_t v16 = w17_16_p[e];
            const uint8_t v0 = static_cast<uint8_t>(v16 & 0xFFu);
            const uint8_t v1 = static_cast<uint8_t>(v16 >> 8u);
            t.f17_16_in16_m0[idx]  = v0;
            t.f17_16_in16_m1b[idx] = t.x20[v1];
            t.f17_16_in16_m01[idx] = static_cast<uint8_t>(v0 ^ v1);
        }
    }

    for (uint32_t i = 0u; i < 255u; ++i) {
        t.prim255_of_bin[i] = 0xFFu;
    }
    for (uint32_t n1 = 0u; n1 < 3u; ++n1) {
        for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
            for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                const uint32_t idx = (85u * n1 + 51u * n2 + 120u * n3) % 255u;
                const uint8_t slot = static_cast<uint8_t>((n1 * 5u + n2) * 17u + n3);
                t.crt255_slot[idx] = slot;
                if (n1 >= 1u && n2 >= 1u && n3 >= 1u) {
                    const uint8_t p_idx = static_cast<uint8_t>(
                        ((n1 - 1u) * 4u + (n2 - 1u)) * 16u + (n3 - 1u));
                    t.prim255_of_bin[idx] = p_idx;
                }
            }
        }
    }
    for (uint32_t u = 0u; u < 255u; ++u) {
        const uint32_t rev = (u == 0u) ? 0u : (255u - u);
        t.rev_crt255_slot[u] = t.crt255_slot[rev];
    }

    uint8_t num[282] = {};
    num[0] = 1u;
    num[255] = 1u;
    uint32_t deg = 255u;
    const uint32_t muls[3] = {3u, 5u, 17u};
    for (uint32_t mi = 0u; mi < 3u; ++mi) {
        const uint32_t sh = muls[mi];
        for (int32_t i = static_cast<int32_t>(deg); i >= 0; --i) {
            num[static_cast<uint32_t>(i) + sh] =
                static_cast<uint8_t>(num[static_cast<uint32_t>(i) + sh] ^ num[static_cast<uint32_t>(i)]);
        }
        deg += sh;
    }
    const uint32_t divs[4] = {1u, 15u, 51u, 85u};
    for (uint32_t di = 0u; di < 4u; ++di) {
        const uint32_t dv = divs[di];
        uint8_t q[282] = {};
        for (int32_t d = static_cast<int32_t>(deg); d >= static_cast<int32_t>(dv); --d) {
            const uint32_t ud = static_cast<uint32_t>(d);
            if (num[ud] != 0u) {
                const uint32_t sh = ud - dv;
                q[sh] = 1u;
                num[sh] ^= 1u;
                num[sh + dv] ^= 1u;
            }
        }
        deg -= dv;
        for (uint32_t i = 0u; i <= deg; ++i) {
            num[i] = q[i];
        }
    }
    uint64_t phi_lo = 0u;
    uint64_t phi_hi = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (num[i] != 0u) phi_lo |= (uint64_t{1u} << i);
        if (num[64u + i] != 0u) phi_hi |= (uint64_t{1u} << i);
    }
    uint64_t rem_lo = phi_lo;
    uint64_t rem_hi = phi_hi;
    for (uint32_t col = 0u; col < 127u; ++col) {
        t.r255_col_lo[col] = rem_lo;
        t.r255_col_hi[col] = rem_hi;
        for (uint32_t u = 0u; u < 64u; ++u) {
            if (((rem_lo >> u) & uint64_t{1u}) != 0u) {
                if (col < 64u) t.r255_row_lo[u] |= (uint64_t{1u} << col);
                else           t.r255_row_hi[u] |= (uint64_t{1u} << (col - 64u));
            }
            if (((rem_hi >> u) & uint64_t{1u}) != 0u) {
                if (col < 64u) t.r255_row_lo[64u + u] |= (uint64_t{1u} << col);
                else           t.r255_row_hi[64u + u] |= (uint64_t{1u} << (col - 64u));
            }
        }
        const uint64_t msb = (rem_hi >> 63u) & uint64_t{1u};
        const uint64_t carry = (rem_lo >> 63u) & uint64_t{1u};
        rem_hi = (rem_hi << 1u) | carry;
        rem_lo = (rem_lo << 1u);
        if (msb != 0u) {
            rem_lo ^= phi_lo;
            rem_hi ^= phi_hi;
        }
    }

    for (uint32_t u = 0u; u < 4369u; ++u) {
        t.crt4369_slot[u] = static_cast<uint16_t>((u % 17u) * 257u + (u % 257u));
        const uint32_t rev = (u == 0u) ? 0u : (4369u - u);
        t.rev_crt4369_slot[u] = static_cast<uint16_t>((rev % 17u) * 257u + (rev % 257u));
    }

    uint16_t adj_nb[274][18] = {};
    uint16_t adj_u[274][18]  = {};
    uint8_t  adj_deg[274]    = {};
    for (uint32_t u = 4096u; u < 4369u; ++u) {
        const uint16_t a = static_cast<uint16_t>(u % 17u);
        const uint16_t b = static_cast<uint16_t>(17u + (u % 257u));
        const uint8_t da = adj_deg[a]++;
        const uint8_t db = adj_deg[b]++;
        adj_nb[a][da] = b;
        adj_u[a][da]  = static_cast<uint16_t>(u);
        adj_nb[b][db] = a;
        adj_u[b][db]  = static_cast<uint16_t>(u);
    }
    uint8_t  vis[274]   = {};
    uint16_t queue[274] = {};
    vis[0] = 1u;
    queue[0] = 0u;
    uint32_t q_head = 0u;
    uint32_t q_tail = 1u;
    uint32_t e_cnt  = 0u;
    while (q_head < q_tail) {
        const uint16_t v = queue[q_head++];
        const uint8_t deg_v = adj_deg[v];
        for (uint8_t di = 0u; di < deg_v; ++di) {
            const uint16_t nb = adj_nb[v][di];
            if (vis[nb] == 0u) {
                vis[nb] = 1u;
                queue[q_tail++] = nb;
                t.crt4369_edge_par[e_cnt] = v;
                t.crt4369_edge_ch[e_cnt]  = nb;
                t.crt4369_edge_u[e_cnt]   = adj_u[v][di];
                ++e_cnt;
            }
        }
    }
    return t;
}

constexpr F2SimdConstTables kF2Tbl = make_f2_const_tables();

constexpr F2Lt256Tables make_lt256_tables() noexcept {
    F2Lt256Tables lt{};
    uint8_t w0[256]  = {};
    uint8_t w1b[256] = {};
    uint8_t w01[256] = {};
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint16_t w = kF2Tbl.w257_zeta[i];
        const uint8_t lo = static_cast<uint8_t>(w & 0xFFu);
        const uint8_t hi = static_cast<uint8_t>(w >> 8u);
        w0[i]  = lo;
        w1b[i] = kF2Tbl.x20[hi];
        w01[i] = static_cast<uint8_t>(lo ^ hi);
    }
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
        const uint32_t r_base = blk * 64u;
        const uint32_t cols   = (blk + 1u) * 64u;
        const size_t   base   = kLt256BlkOff[blk];
        for (uint32_t rl = 0u; rl < 64u; ++rl) {
            const uint32_t r = r_base + rl;
            const size_t row_off = base + static_cast<size_t>(rl) * cols;
            for (uint32_t c = 0u; c <= r; ++c) {
                const uint32_t d = r - c;
                lt.m0[row_off + c]  = w0[d];
                lt.m1b[row_off + c] = w1b[d];
                lt.m01[row_off + c] = w01[d];
            }
        }
    }
    return lt;
}

constexpr F2Lt256Tables kLt256 = make_lt256_tables();

static_assert(kF2Tbl.w257_zeta[0] == 1u, "W257 Zeta DC term must equal 1");
static_assert(kF2Tbl.crt4369_edge_u[272] >= 4096u, "CRT-4369 BFS tree must span all 273 edges");
static_assert(kF2Tbl.sq8[0x03u] == 0x05u, "GF8 squaring LUT sanity");

inline uint16_t gf16_sq_fast(uint16_t v) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(v & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(v >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(kF2Tbl.sq8[a0] ^ kF2Tbl.x20_sq8[a1]);
    const uint8_t c1 = kF2Tbl.sq8[a1];
    return static_cast<uint16_t>(static_cast<uint16_t>(c0) |
                                 (static_cast<uint16_t>(c1) << 8u));
}

inline size_t f2_dec_strip_bytes(const F2Plan& plan) noexcept {
    if (plan.p == 4369u) {
        if (plan.r <= 32u) return 32u;
        if (plan.r <= 64u) return 16u;
        return 8u;
    }
    if (plan.r <= 32u) return 64u;
    if (plan.r <= 64u) return 32u;
    return 16u;
}

inline size_t f2_dft_work_strips(const F2Plan& plan) noexcept {
    if (plan.p == 255u) {
        return 336u;
    }
    if (plan.p == 257u) {
        return kDft257WorkStrips;
    }
    return 4369u + 257u + kDft257WorkStrips; // 5523
}

// ============================================================================
// Strip-Batched Zeta & Exact 5,683-mul Short-Karatsuba (Public API Contract)
// ============================================================================

void zeta_strip(const lynx_internal::KernelTable& kt,
                uint8_t*                          arr,
                uint32_t                          n_bits,
                size_t                            len,
                size_t                            stride) noexcept {
    const uint32_t n = uint32_t{1u} << n_bits;
    for (uint32_t bit = 0u; bit < n_bits; ++bit) {
        const uint32_t step = uint32_t{1u} << bit;
        for (uint32_t i = 0u; i < n; ++i) {
            if ((i & step) == 0u) {
                kt.xor_acc(arr + static_cast<size_t>(i) * stride,
                           arr + static_cast<size_t>(i | step) * stride,
                           len);
            }
        }
    }
}

void full_kara_gf16_strip(const lynx_internal::KernelTable& kt,
                          const uint8_t*                    A,
                          const uint16_t*                   W,
                          uint8_t*                          out,
                          uint32_t                          n,
                          size_t                            len,
                          size_t                            stride,
                          uint8_t*                          tmp,
                          uint32_t*                         mul_count) noexcept {
    if (n == 1u) {
        const uint16_t w0 = W[0];
        if (w0 == 0u) {
            memset(out, 0, len);
        } else if (w0 == 1u) {
            memcpy(out, A, len);
        } else {
            kt.gf16_mul(out, A, w0, len);
            if (mul_count != nullptr) {
                ++(*mul_count);
            }
        }
        memset(out + stride, 0, len);
        return;
    }
    uint16_t any_w = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        any_w = static_cast<uint16_t>(any_w | W[i]);
    }
    if (any_w == 0u) {
        for (uint32_t i = 0u; i < 2u * n; ++i) {
            memset(out + static_cast<size_t>(i) * stride, 0, len);
        }
        return;
    }
    const uint32_t h = n >> 1u;
    const uint8_t* A0 = A;
    const uint8_t* A1 = A + static_cast<size_t>(h) * stride;
    const uint16_t* W0 = W;
    const uint16_t* W1 = W + h;
    full_kara_gf16_strip(kt, A0, W0, out, h, len, stride, tmp, mul_count);
    full_kara_gf16_strip(kt, A1, W1, out + static_cast<size_t>(n) * stride, h, len, stride, tmp, mul_count);
    uint8_t* A01 = tmp;
    uint8_t* P2  = tmp + static_cast<size_t>(h) * stride;
    uint8_t* sub = tmp + static_cast<size_t>(h + n) * stride;
    uint16_t W01[128];
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_diff(A0 + static_cast<size_t>(i) * stride,
                    A1 + static_cast<size_t>(i) * stride,
                    A01 + static_cast<size_t>(i) * stride,
                    len);
        W01[i] = static_cast<uint16_t>(W0[i] ^ W1[i]);
    }
    full_kara_gf16_strip(kt, A01, W01, P2, h, len, stride, sub, mul_count);
    for (uint32_t i = 0u; i < n; ++i) {
        uint8_t* p2i = P2 + static_cast<size_t>(i) * stride;
        kt.xor_acc(p2i, out + static_cast<size_t>(i) * stride, len);
        kt.xor_acc(p2i, out + static_cast<size_t>(n + i) * stride, len);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   P2 + static_cast<size_t>(i) * stride,
                   len);
    }
}

void short_kara_gf16_strip(const lynx_internal::KernelTable& kt,
                           const uint8_t*                    A,
                           const uint16_t*                   W,
                           uint8_t*                          out,
                           uint32_t                          n,
                           size_t                            len,
                           size_t                            stride,
                           uint8_t*                          tmp,
                           uint32_t*                         mul_count) noexcept {
    if (n == 1u) {
        const uint16_t w0 = W[0];
        if (w0 == 0u) {
            memset(out, 0, len);
        } else if (w0 == 1u) {
            memcpy(out, A, len);
        } else {
            kt.gf16_mul(out, A, w0, len);
            if (mul_count != nullptr) {
                ++(*mul_count);
            }
        }
        return;
    }
    uint16_t any_w = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        any_w = static_cast<uint16_t>(any_w | W[i]);
    }
    if (any_w == 0u) {
        for (uint32_t i = 0u; i < n; ++i) {
            memset(out + static_cast<size_t>(i) * stride, 0, len);
        }
        return;
    }
    const uint32_t h = n >> 1u;
    const uint8_t* A0 = A;
    const uint8_t* A1 = A + static_cast<size_t>(h) * stride;
    const uint16_t* W0 = W;
    const uint16_t* W1 = W + h;
    full_kara_gf16_strip(kt, A0, W0, out, h, len, stride, tmp, mul_count);
    uint8_t* T   = tmp;
    uint8_t* sub = tmp + static_cast<size_t>(h) * stride;
    short_kara_gf16_strip(kt, A0, W1, T, h, len, stride, sub, mul_count);
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   T + static_cast<size_t>(i) * stride,
                   len);
    }
    short_kara_gf16_strip(kt, A1, W0, T, h, len, stride, sub, mul_count);
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   T + static_cast<size_t>(i) * stride,
                   len);
    }
}

// ============================================================================
// Split-(lo, hi) Pure-GF(2^8) 3-Way LowerTri256 Rader-Zeta DFT-257 Engine!
// `buf` requires `4 * 256 * half = 512 * W` bytes (buf0=A_lo, buf1=A_hi, buf2=C_hi, buf3=A_01).
// On entry:  buf0 = A_lo[256 * half], buf1 = A_hi[256 * half] (pre-Zeta).
// On exit:   buf0 = C_lo[256 * half], buf2 = C_hi[256 * half] (post-Zeta!).
// If `has_in0`, `in0_lo` and `in0_hi` (each `half` bytes) are XORed into C[255] before final Zeta;
// if `out0_lo != nullptr`, writes `out[0] = (in0 ^ A_zeta[0])`!
// ============================================================================

void dft257_split_rader_core(const lynx_internal::KernelTable& kt,
                             uint8_t*                          buf,
                             const uint8_t*                    in0_lo,
                             const uint8_t*                    in0_hi,
                             uint8_t*                          out0_lo,
                             uint8_t*                          out0_hi,
                             size_t                            half) noexcept {
    const size_t blk256 = 256u * half;
    uint8_t* buf0 = buf + 0u * blk256; // A_lo -> C_lo
    uint8_t* buf1 = buf + 1u * blk256; // A_hi (dead after M1b)
    uint8_t* buf2 = buf + 2u * blk256; // C_hi (P0 -> P0 ^ P2)
    uint8_t* buf3 = buf + 3u * blk256; // A_01 = A_lo ^ A_hi

    // 1. Forward 8-bit Zeta on A_lo and A_hi.
    zeta_strip(kt, buf0, 8u, half, half);
    zeta_strip(kt, buf1, 8u, half, half);

    if (out0_lo != nullptr) {
        if (in0_lo != nullptr) {
            kt.xor_diff(in0_lo, buf0, out0_lo, half);
            kt.xor_diff(in0_hi, buf1, out0_hi, half);
        } else {
            memcpy(out0_lo, buf0, half);
            memcpy(out0_hi, buf1, half);
        }
    }

    // 2. A_01 = A_lo ^ A_hi in ONE shot!
    kt.xor_diff(buf0, buf1, buf3, blk256);

    const uint8_t* in_lo[256];
    const uint8_t* in_hi[256];
    const uint8_t* in_01[256];
    uint8_t* out_lo[256];
    uint8_t* out_hi[256];
    for (uint32_t i = 0u; i < 256u; ++i) {
        in_lo[i]  = buf0 + static_cast<size_t>(i) * half;
        in_hi[i]  = buf1 + static_cast<size_t>(i) * half;
        in_01[i]  = buf3 + static_cast<size_t>(i) * half;
        out_lo[i] = buf0 + static_cast<size_t>(i) * half;
        out_hi[i] = buf2 + static_cast<size_t>(i) * half;
    }

    // 3. 4-block Lower-Triangular 256x256 3-way GF(2^8) product (12 calls total!):
    //    buf2 = M0 * A_lo  (after this, buf0=A_lo is DEAD!)
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
        const uint32_t r0 = blk * 64u;
        const uint32_t cols = (blk + 1u) * 64u;
        kt.gf8_mul_add_batch(kLt256.m0 + kLt256BlkOff[blk], 64u, cols,
                             in_lo, out_hi + r0, half, false);
    }
    //    buf0 = M1b * A_hi (overwrites dead A_lo; after this, buf1=A_hi is DEAD!)
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
        const uint32_t r0 = blk * 64u;
        const uint32_t cols = (blk + 1u) * 64u;
        kt.gf8_mul_add_batch(kLt256.m1b + kLt256BlkOff[blk], 64u, cols,
                             in_hi, out_lo + r0, half, false);
    }
    //    buf0 = P1 ^ P0 = C_lo!
    kt.xor_acc(buf0, buf2, blk256);
    //    buf2 = P0 ^ M01 * A_01 = C_hi!
    for (uint32_t blk = 0u; blk < 4u; ++blk) {
        const uint32_t r0 = blk * 64u;
        const uint32_t cols = (blk + 1u) * 64u;
        kt.gf8_mul_add_batch(kLt256.m01 + kLt256BlkOff[blk], 64u, cols,
                             in_01, out_hi + r0, half, true);
    }

    if (in0_lo != nullptr) {
        kt.xor_acc(buf0 + 255u * half, in0_lo, half);
        kt.xor_acc(buf2 + 255u * half, in0_hi, half);
    }

    // 4. Inverse 8-bit Zeta on C_lo (buf0) and C_hi (buf2).
    zeta_strip(kt, buf0, 8u, half, half);
    zeta_strip(kt, buf2, 8u, half, half);
}

// ============================================================================
// Multi-Stream Batched XOR & Fast 1x-Read Syndrome Accumulation
// ============================================================================

inline void xor_streams_into(const lynx_internal::KernelTable& kt,
                             uint8_t*                          dst,
                             const uint8_t* const*             srcs,
                             uint32_t                          src_count,
                             size_t                            len,
                             bool                              accumulate) noexcept {
    if (src_count == 0u) {
        if (!accumulate) {
            memset(dst, 0, len);
        }
        return;
    }
    if (src_count == 1u) {
        if (accumulate) {
            kt.xor_acc(dst, srcs[0], len);
        } else {
            memcpy(dst, srcs[0], len);
        }
        return;
    }
    kt.xor_multi_region(dst, srcs, src_count, len, accumulate);
}

// Fast 1x-read j-outer accumulation of B rows (`row0 .. row0 + B - 1`) for p=255 into
// CRT-permuted `grid[(crt_slot[dst_u] * B + b) * len]`! Reads each shard strictly ONCE across all B rows!
void accumulate_rows_255_jouter(const F2Plan&                     plan,
                                const lynx_internal::KernelTable& kt,
                                const uint8_t* const*             shards,
                                const uint8_t*                    is_erased,
                                uint32_t                          row0,
                                uint32_t                          B,
                                size_t                            subpacket_bytes,
                                size_t                            off,
                                size_t                            len,
                                uint8_t*                          grid) noexcept {
    const size_t W = static_cast<size_t>(B) * len;
    memset(grid, 0, 255u * W);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_erased[j] != 0u) {
            continue;
        }
        uint32_t sh[8];
        for (uint32_t b = 0u; b < B; ++b) {
            sh[b] = ((row0 + b) * j) % 255u;
        }
        const uint8_t* sj = shards[j] + off;
        for (uint32_t u = 0u; u < 128u; ++u) {
            const uint8_t* src = sj + static_cast<size_t>(u) * subpacket_bytes;
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t du = (u + sh[b] >= 255u) ? (u + sh[b] - 255u) : (u + sh[b]);
                kt.xor_acc(grid + static_cast<size_t>(kF2Tbl.crt255_slot[du]) * W +
                               static_cast<size_t>(b) * len,
                           src, len);
            }
        }
    }
}

// Accumulate a single spatial syndrome row `row` in natural u-order [0..p-1] of width `len`.
// Uses 2-range contiguous shift-XOR when `len == subpacket_bytes && !is_odd_tail`,
// else fast sequential j-outer `kt.xor_acc`!
void accumulate_row_natural_f2(const F2Plan&                     plan,
                               const lynx_internal::KernelTable& kt,
                               const uint8_t* const*             shards,
                               const uint8_t*                    is_erased,
                               uint32_t                          row,
                               size_t                            subpacket_bytes,
                               size_t                            off,
                               size_t                            len,
                               bool                              is_odd_tail,
                               uint8_t*                          dst_buf) noexcept {
    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;

    if (!is_odd_tail && len == subpacket_bytes) {
        const size_t shard_bytes = static_cast<size_t>(alpha) * subpacket_bytes;
        if (row == 0u) {
            const uint8_t* batch[kXorBatchMax];
            uint32_t b_cnt = 0u;
            bool acc = false;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (is_erased[j] != 0u) continue;
                batch[b_cnt++] = shards[j];
                if (b_cnt == kXorBatchMax) {
                    kt.xor_multi_region(dst_buf, batch, b_cnt, shard_bytes, acc);
                    acc = true;
                    b_cnt = 0u;
                }
            }
            if (b_cnt > 0u) {
                xor_streams_into(kt, dst_buf, batch, b_cnt, shard_bytes, acc);
                acc = true;
            }
            if (!acc) {
                memset(dst_buf, 0, shard_bytes);
            }
            if (p > alpha) {
                memset(dst_buf + shard_bytes, 0, static_cast<size_t>(p - alpha) * subpacket_bytes);
            }
            return;
        }
        memset(dst_buf, 0, static_cast<size_t>(p) * subpacket_bytes);
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) continue;
            const uint32_t shift = (row * j) % p;
            const uint32_t n1 = (alpha <= p - shift) ? alpha : (p - shift);
            kt.xor_acc(dst_buf + static_cast<size_t>(shift) * subpacket_bytes,
                       shards[j],
                       static_cast<size_t>(n1) * subpacket_bytes);
            if (n1 < alpha) {
                kt.xor_acc(dst_buf,
                           shards[j] + static_cast<size_t>(n1) * subpacket_bytes,
                           static_cast<size_t>(alpha - n1) * subpacket_bytes);
            }
        }
        return;
    }

    memset(dst_buf, 0, static_cast<size_t>(p) * len);
    if (is_odd_tail) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) continue;
            const uint32_t shift = (row * j) % p;
            const uint8_t* sj = shards[j] + off;
            for (uint32_t u = 0u; u < alpha; ++u) {
                const uint32_t du = (u + shift >= p) ? (u + shift - p) : (u + shift);
                dst_buf[static_cast<size_t>(du) * len] = static_cast<uint8_t>(
                    dst_buf[static_cast<size_t>(du) * len] ^ sj[static_cast<size_t>(u) * subpacket_bytes]);
            }
        }
        return;
    }

    if (row == 0u) {
        const uint8_t* srcs[kXorBatchMax];
        for (uint32_t u = 0u; u < alpha; ++u) {
            uint8_t* dst = dst_buf + static_cast<size_t>(u) * len;
            const size_t u_off = static_cast<size_t>(u) * subpacket_bytes + off;
            bool acc = false;
            uint32_t bc = 0u;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (is_erased[j] != 0u) continue;
                srcs[bc++] = shards[j] + u_off;
                if (bc == kXorBatchMax) {
                    kt.xor_multi_region(dst, srcs, bc, len, acc);
                    acc = true;
                    bc = 0u;
                }
            }
            if (bc > 0u) {
                xor_streams_into(kt, dst, srcs, bc, len, acc);
            }
        }
        return;
    }

    // When `len >= 64 && subpacket_bytes <= 1024` (sequential/L1-friendly subpacket stride),
    // j-outer 1x-read xor_acc wins by 1.3-1.4x; otherwise (4 KiB/8 KiB power-of-2 subpacket
    // strides or tiny len < 64 strips) kXorBatchMax-way (16-way) batched dst_u-outer
    // xor_multi_region avoids 4 KiB/8 KiB set aliasing and cuts indirect call count!
    if (len >= 64u && subpacket_bytes <= 1024u) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) continue;
            const uint32_t shift = (row * j) % p;
            const uint8_t* sj = shards[j] + off;
            for (uint32_t u = 0u; u < alpha; ++u) {
                const uint32_t du = (u + shift >= p) ? (u + shift - p) : (u + shift);
                kt.xor_acc(dst_buf + static_cast<size_t>(du) * len,
                           sj + static_cast<size_t>(u) * subpacket_bytes,
                           len);
            }
        }
        return;
    }

    uint32_t shifts[kMaxNodes];
    uint32_t act_j[kMaxNodes];
    uint32_t act_cnt = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_erased[j] != 0u) continue;
        act_j[act_cnt]  = j;
        shifts[act_cnt] = (row * j) % p;
        ++act_cnt;
    }
    const uint8_t* srcs[kXorBatchMax];
    for (uint32_t du = 0u; du < p; ++du) {
        uint8_t* dst = dst_buf + static_cast<size_t>(du) * len;
        bool acc = false;
        uint32_t bc = 0u;
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            const uint32_t sh = shifts[ai];
            const uint32_t u = (du >= sh) ? (du - sh) : (du + p - sh);
            if (u < alpha) {
                srcs[bc++] = shards[act_j[ai]] + static_cast<size_t>(u) * subpacket_bytes + off;
                if (bc == kXorBatchMax) {
                    kt.xor_multi_region(dst, srcs, bc, len, acc);
                    acc = true;
                    bc = 0u;
                }
            }
        }
        if (bc > 0u) {
            xor_streams_into(kt, dst, srcs, bc, len, acc);
        } else if (!acc) {
            memset(dst, 0, len);
        }
    }
}

// ============================================================================
// Primitive-Only Batched Forward & Inverse DFTs (255, 257 Split, 4369 Split)
// ============================================================================

void dft255_prim_fwd_packed(const lynx_internal::KernelTable& kt,
                            const uint8_t*                    grid,
                            uint8_t*                          tmp,
                            uint8_t*                          spec_buf,
                            uint32_t                          cnt,
                            uint32_t                          row0,
                            uint32_t                          B,
                            size_t                            len) noexcept {
    const size_t W = static_cast<size_t>(B) * len;
    const size_t block85 = 85u * W;
    const size_t block17 = 17u * W;

    const uint8_t* x0 = grid;
    const uint8_t* x1 = grid + block85;
    const uint8_t* x2 = grid + 2u * block85;
    uint8_t* g1_0  = tmp;
    uint8_t* g1_1  = tmp + block85;
    uint8_t* s_tmp = tmp + 2u * block85;

    kt.xor_diff(x1, x2, s_tmp, block85);
    kt.gf8_mul(g1_0, s_tmp, kF2Tbl.w3, block85);
    kt.xor_acc(g1_0, x0, block85);
    kt.xor_acc(g1_0, x2, block85);
    kt.xor_diff(g1_0, s_tmp, g1_1, block85);

    for (uint32_t k1i = 0u; k1i < 2u; ++k1i) {
        const uint8_t* src_k1 = (k1i == 0u) ? g1_0 : g1_1;
        const uint8_t* in5[5] = {
            src_k1 + 0u * block17, src_k1 + 1u * block17, src_k1 + 2u * block17,
            src_k1 + 3u * block17, src_k1 + 4u * block17
        };
        uint8_t* out4[4] = {
            s_tmp + 0u * block17, s_tmp + 1u * block17,
            s_tmp + 2u * block17, s_tmp + 3u * block17
        };
        kt.gf8_mul_add_batch(kF2Tbl.f5_gf8_no0, 4u, 5u, in5, out4, block17, false);

        for (uint32_t k2i = 0u; k2i < 4u; ++k2i) {
            const uint8_t* row17 = s_tmp + static_cast<size_t>(k2i) * block17;
            const uint8_t* in17[17];
            for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                in17[n3] = row17 + static_cast<size_t>(n3) * W;
            }
            uint8_t* out16[16];
            const uint32_t base_p = (k1i * 4u + k2i) * 16u;
            for (uint32_t k3i = 0u; k3i < 16u; ++k3i) {
                out16[k3i] = spec_buf + (static_cast<size_t>(base_p + k3i) * cnt + row0) * len;
            }
            kt.gf8_mul_add_batch(kF2Tbl.f17_gf8_no0, 16u, 17u, in17, out16, W, false);
        }
    }
}

void dft255_prim_inv_and_store_packed(const lynx_internal::KernelTable& kt,
                                      const uint8_t*                    spec_buf,
                                      uint8_t*                          bufA,
                                      uint8_t*                          bufB,
                                      uint32_t                          cnt,
                                      uint32_t                          row0,
                                      uint32_t                          B,
                                      size_t                            subpacket_bytes,
                                      size_t                            off,
                                      size_t                            len,
                                      uint8_t* const*                   staged_outs) noexcept {
    const size_t W = static_cast<size_t>(B) * len;
    const size_t block17 = 17u * W;
    const size_t block85 = 85u * W;

    for (uint32_t n1i = 0u; n1i < 2u; ++n1i) {
        for (uint32_t n2i = 0u; n2i < 4u; ++n2i) {
            const uint32_t base_p = (n1i * 4u + n2i) * 16u;
            const uint8_t* in16[16];
            for (uint32_t n3i = 0u; n3i < 16u; ++n3i) {
                in16[n3i] = spec_buf + (static_cast<size_t>(base_p + n3i) * cnt + row0) * len;
            }
            uint8_t* dst17_base = bufA + static_cast<size_t>(n1i * 4u + n2i) * block17;
            uint8_t* out17[17];
            for (uint32_t k3 = 0u; k3 < 17u; ++k3) {
                out17[k3] = dst17_base + static_cast<size_t>(k3) * W;
            }
            kt.gf8_mul_add_batch(kF2Tbl.f17_gf8_in16, 17u, 16u, in16, out17, W, false);
        }
    }

    for (uint32_t n1i = 0u; n1i < 2u; ++n1i) {
        const uint8_t* src_n1 = bufA + static_cast<size_t>(n1i * 4u) * block17;
        const uint8_t* in4[4] = {
            src_n1 + 0u * block17, src_n1 + 1u * block17,
            src_n1 + 2u * block17, src_n1 + 3u * block17
        };
        uint8_t* dst_n1 = bufB + static_cast<size_t>(n1i) * block85;
        uint8_t* out5[5] = {
            dst_n1 + 0u * block17, dst_n1 + 1u * block17, dst_n1 + 2u * block17,
            dst_n1 + 3u * block17, dst_n1 + 4u * block17
        };
        kt.gf8_mul_add_batch(kF2Tbl.f5_gf8_in4, 5u, 4u, in4, out5, block17, false);
    }

    const uint8_t* x1 = bufB;
    const uint8_t* x2 = bufB + block85;
    uint8_t* y0 = bufA;
    uint8_t* y1 = bufA + block85;
    uint8_t* y2 = bufA + 2u * block85;
    kt.xor_diff(x1, x2, y0, block85);
    kt.gf8_mul(y1, y0, kF2Tbl.w3, block85);
    kt.xor_acc(y1, x2, block85);
    kt.xor_diff(y1, y0, y2, block85);

    const uint8_t* hi_ptrs[127];
    for (uint32_t d = 0u; d < 127u; ++d) {
        hi_ptrs[d] = bufA + static_cast<size_t>(kF2Tbl.rev_crt255_slot[128u + d]) * W;
    }
    const uint8_t* srcs[128];
    for (uint32_t u = 0u; u < 128u; ++u) {
        const uint64_t r_lo = kF2Tbl.r255_row_lo[u];
        const uint64_t r_hi = kF2Tbl.r255_row_hi[u];
        uint32_t s_cnt = 0u;
        srcs[s_cnt++] = bufA + static_cast<size_t>(kF2Tbl.rev_crt255_slot[u]) * W;
        for (uint32_t bit = 0u; bit < 64u; ++bit) {
            if (((r_lo >> bit) & uint64_t{1u}) != 0u) srcs[s_cnt++] = hi_ptrs[bit];
        }
        for (uint32_t bit = 0u; bit < 63u; ++bit) {
            if (((r_hi >> bit) & uint64_t{1u}) != 0u) srcs[s_cnt++] = hi_ptrs[64u + bit];
        }
        bool acc = false;
        for (uint32_t s0 = 0u; s0 < s_cnt; s0 += kXorBatchMax) {
            const uint32_t lim = (s_cnt - s0 < kXorBatchMax) ? (s_cnt - s0) : kXorBatchMax;
            xor_streams_into(kt, bufB, srcs + s0, lim, W, acc);
            acc = true;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            memcpy(staged_outs[row0 + b] + static_cast<size_t>(u) * subpacket_bytes + off,
                   bufB + static_cast<size_t>(b) * len,
                   len);
        }
    }
}

// Forward primitive-only Split-(lo, hi) DFT-257 on B packed rows!
// Accumulates B rows into interleaved `s_tmp[257 * len]` one row at a time (or 1x-read),
// deinterleaves ONCE into `work` (`A_lo[256*Wh], A_hi[256*Wh]`, `Wh = B * half`), runs
// 4-block LowerTri256, and scatters split `(lo, hi)` directly into `spec_buf`!
void dft257_split_fwd_batch(const F2Plan&                     plan,
                            const lynx_internal::KernelTable& kt,
                            const uint8_t* const*             shards,
                            const uint8_t*                    is_erased,
                            uint8_t*                          work,
                            uint8_t*                          spec_buf,
                            uint32_t                          cnt,
                            uint32_t                          row0,
                            uint32_t                          B,
                            size_t                            subpacket_bytes,
                            size_t                            off,
                            size_t                            len,
                            bool                              is_odd_tail) noexcept {
    const size_t half = len >> 1u;
    const size_t Wh   = static_cast<size_t>(B) * half;
    const size_t blk256 = 256u * Wh;
    uint8_t* A_lo = work + 0u * blk256;
    uint8_t* A_hi = work + 1u * blk256;
    // Borrow `buf2 + buf3` (2 * 256 * Wh = 256 * B * len >= 257 * len whenever B >= 2;
    // when B == 1, `buf2 + buf3` = 256 * len and `in0` sits on stack, so use `buf2` for 257*len?
    // Wait: `work` has `513 * B * len` = `1026 * Wh`, so `buf2` starts at `512 * Wh` and has
    // `514 * Wh = 257 * B * len >= 257 * len` ALWAYS!)
    uint8_t* s_nat = work + 2u * blk256;
    alignas(64) uint8_t in0_lo[2048u];
    alignas(64) uint8_t in0_hi[2048u];

    for (uint32_t b = 0u; b < B; ++b) {
        accumulate_row_natural_f2(plan, kt, shards, is_erased, row0 + b,
                                  subpacket_bytes, off, len, is_odd_tail, s_nat);
        // Deinterleave ONCE: u=0 -> in0[b], u=1..256 -> A[g257_inv_log[u]][b]!
        deinterleave_u16_split(s_nat,
                               in0_lo + static_cast<size_t>(b) * half,
                               in0_hi + static_cast<size_t>(b) * half,
                               half);
        for (uint32_t m = 0u; m < 256u; ++m) {
            const uint32_t u = kF2Tbl.g257_inv[m];
            deinterleave_u16_split(s_nat + static_cast<size_t>(u) * len,
                                   A_lo + static_cast<size_t>(m) * Wh + static_cast<size_t>(b) * half,
                                   A_hi + static_cast<size_t>(m) * Wh + static_cast<size_t>(b) * half,
                                   half);
        }
    }

    dft257_split_rader_core(kt, work, in0_lo, in0_hi, nullptr, nullptr, Wh);

    const uint8_t* C_lo = work + 0u * blk256;
    const uint8_t* C_hi = work + 2u * blk256;
    for (uint32_t k = 0u; k < 256u; ++k) {
        const uint32_t pidx = static_cast<uint32_t>(kF2Tbl.g257_pow[k]) - 1u;
        uint8_t* bin_lo = spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + row0) * half;
        uint8_t* bin_hi = spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + cnt + row0) * half;
        memcpy(bin_lo, C_lo + static_cast<size_t>(k) * Wh, Wh);
        memcpy(bin_hi, C_hi + static_cast<size_t>(k) * Wh, Wh);
    }
}

// Inverse primitive-only Split-(lo, hi) DFT-257 + fused reversal + 1-XOR Phi_257 reduction + re-interleave!
void dft257_split_inv_and_store_batch(const lynx_internal::KernelTable& kt,
                                      const uint8_t*                    spec_buf,
                                      uint8_t*                          work,
                                      uint32_t                          cnt,
                                      uint32_t                          row0,
                                      uint32_t                          B,
                                      size_t                            subpacket_bytes,
                                      size_t                            off,
                                      size_t                            len,
                                      bool                              is_odd_tail,
                                      uint8_t* const*                   staged_outs) noexcept {
    const size_t half = len >> 1u;
    const size_t Wh   = static_cast<size_t>(B) * half;
    const size_t blk256 = 256u * Wh;
    uint8_t* A_lo = work + 0u * blk256;
    uint8_t* A_hi = work + 1u * blk256;

    for (uint32_t m = 0u; m < 256u; ++m) {
        const uint32_t pidx = static_cast<uint32_t>(kF2Tbl.g257_inv[m]) - 1u;
        const uint8_t* bin_lo = spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + row0) * half;
        const uint8_t* bin_hi = spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + cnt + row0) * half;
        memcpy(A_lo + static_cast<size_t>(m) * Wh, bin_lo, Wh);
        memcpy(A_hi + static_cast<size_t>(m) * Wh, bin_hi, Wh);
    }

    alignas(64) uint8_t out0_lo[2048u];
    alignas(64) uint8_t out0_hi[2048u];
    alignas(64) uint8_t tmp_lo[2048u];
    alignas(64) uint8_t tmp_hi[2048u];
    alignas(64) uint8_t inter_buf[512u];

    dft257_split_rader_core(kt, work, nullptr, nullptr, out0_lo, out0_hi, Wh);

    const uint8_t* C_lo = work + 0u * blk256;
    const uint8_t* C_hi = work + 2u * blk256;
    // rev[256] = out[1] = C[0]!
    kt.xor_acc(out0_lo, C_lo, Wh);
    kt.xor_acc(out0_hi, C_hi, Wh);
    for (uint32_t b = 0u; b < B; ++b) {
        if (is_odd_tail) {
            staged_outs[row0 + b][off] = out0_lo[b];
        } else {
            interleave_u16_split(out0_lo + static_cast<size_t>(b) * half,
                                 out0_hi + static_cast<size_t>(b) * half,
                                 staged_outs[row0 + b] + off,
                                 half);
        }
    }
    for (uint32_t u = 1u; u < 256u; ++u) {
        const uint32_t k = kF2Tbl.g257_log[257u - u];
        kt.xor_diff(C_lo + static_cast<size_t>(k) * Wh, C_lo, tmp_lo, Wh);
        kt.xor_diff(C_hi + static_cast<size_t>(k) * Wh, C_hi, tmp_hi, Wh);
        for (uint32_t b = 0u; b < B; ++b) {
            if (is_odd_tail) {
                staged_outs[row0 + b][static_cast<size_t>(u) * subpacket_bytes + off] = tmp_lo[b];
            } else {
                interleave_u16_split(tmp_lo + static_cast<size_t>(b) * half,
                                     tmp_hi + static_cast<size_t>(b) * half,
                                     inter_buf, half);
                memcpy(staged_outs[row0 + b] + static_cast<size_t>(u) * subpacket_bytes + off,
                       inter_buf, len);
            }
        }
    }
}

// Forward primitive-only Split-(lo, hi) Good-Thomas DFT-4369 on row `row`!
// `grid` holds 4369 * len bytes = grid_lo[4369*half] + grid_hi[4369*half].
// `aux` holds max(4369*len, 512*G*len) bytes (and >= 3*17*16*half).
void dft4369_split_fwd_row(const F2Plan&                     plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           const uint8_t*                    is_erased,
                           uint8_t*                          grid,
                           uint8_t*                          aux,
                           uint8_t*                          spec_buf,
                           uint32_t                          cnt,
                           uint32_t                          row,
                           uint32_t                          G,
                           size_t                            subpacket_bytes,
                           size_t                            off,
                           size_t                            len,
                           bool                              is_odd_tail) noexcept {
    const size_t half = len >> 1u;
    uint8_t* grid_lo = grid;
    uint8_t* grid_hi = grid + 4369u * half;

    // 1. Accumulate natural spatial syndrome into `aux` (4369 * len), then deinterleave ONCE into CRT grid!
    accumulate_row_natural_f2(plan, kt, shards, is_erased, row,
                              subpacket_bytes, off, len, is_odd_tail, aux);
    for (uint32_t u = 0u; u < 4369u; ++u) {
        const size_t slot = static_cast<size_t>(kF2Tbl.crt4369_slot[u]) * half;
        deinterleave_u16_split(aux + static_cast<size_t>(u) * len,
                               grid_lo + slot, grid_hi + slot, half);
    }

    // 2. 257 column 17-point DFTs (16 x 17, skipping k1=0!) in 16-col tiles via 3-way GF(2^8)!
    const size_t row257_h = 257u * half;
    for (uint32_t n2_0 = 0u; n2_0 < 257u; n2_0 += 16u) {
        const uint32_t tcols = (257u - n2_0 < 16u) ? (257u - n2_0) : 16u;
        const size_t th = static_cast<size_t>(tcols) * half;
        uint8_t* tmp01 = aux;                         // 17 * th
        uint8_t* out_lo_b = tmp01 + 17u * th;         // 16 * th
        uint8_t* out_hi_b = out_lo_b + 16u * th;      // 16 * th

        const uint8_t* in_lo[17];
        const uint8_t* in_hi[17];
        const uint8_t* in_01[17];
        for (uint32_t n1 = 0u; n1 < 17u; ++n1) {
            const size_t pos = static_cast<size_t>(n1) * row257_h + static_cast<size_t>(n2_0) * half;
            in_lo[n1] = grid_lo + pos;
            in_hi[n1] = grid_hi + pos;
            uint8_t* s = tmp01 + static_cast<size_t>(n1) * th;
            kt.xor_diff(in_lo[n1], in_hi[n1], s, th);
            in_01[n1] = s;
        }
        uint8_t* out_lo[16];
        uint8_t* out_hi[16];
        for (uint32_t k1i = 0u; k1i < 16u; ++k1i) {
            out_lo[k1i] = out_lo_b + static_cast<size_t>(k1i) * th;
            out_hi[k1i] = out_hi_b + static_cast<size_t>(k1i) * th;
        }
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_no0_m0,  16u, 17u, in_lo, out_hi, th, false);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_no0_m1b, 16u, 17u, in_hi, out_lo, th, false);
        kt.xor_acc(out_lo_b, out_hi_b, 16u * th);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_no0_m01, 16u, 17u, in_01, out_hi, th, true);

        for (uint32_t k1i = 0u; k1i < 16u; ++k1i) {
            const size_t pos = static_cast<size_t>(k1i + 1u) * row257_h + static_cast<size_t>(n2_0) * half;
            memcpy(grid_lo + pos, out_lo[k1i], th);
            memcpy(grid_hi + pos, out_hi[k1i], th);
        }
    }

    // 3. 16 row 257-point split LowerTri256 DFTs (k1 = 1..16) in batches of G rows!
    alignas(64) uint8_t in0_lo[2048u];
    alignas(64) uint8_t in0_hi[2048u];
    for (uint32_t k1_0 = 0u; k1_0 < 16u; k1_0 += G) {
        const uint32_t cur_g = (16u - k1_0 < G) ? (16u - k1_0) : G;
        const size_t Wgh = static_cast<size_t>(cur_g) * half;
        const size_t blk256 = 256u * Wgh;
        uint8_t* A_lo = aux + 0u * blk256;
        uint8_t* A_hi = aux + 1u * blk256;

        for (uint32_t g = 0u; g < cur_g; ++g) {
            const uint8_t* r_lo = grid_lo + static_cast<size_t>(k1_0 + 1u + g) * row257_h;
            const uint8_t* r_hi = grid_hi + static_cast<size_t>(k1_0 + 1u + g) * row257_h;
            memcpy(in0_lo + static_cast<size_t>(g) * half, r_lo, half);
            memcpy(in0_hi + static_cast<size_t>(g) * half, r_hi, half);
            for (uint32_t m = 0u; m < 256u; ++m) {
                const uint32_t u = kF2Tbl.g257_inv[m];
                memcpy(A_lo + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half,
                       r_lo + static_cast<size_t>(u) * half, half);
                memcpy(A_hi + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half,
                       r_hi + static_cast<size_t>(u) * half, half);
            }
        }
        dft257_split_rader_core(kt, aux, in0_lo, in0_hi, nullptr, nullptr, Wgh);

        const uint8_t* C_lo = aux + 0u * blk256;
        const uint8_t* C_hi = aux + 2u * blk256;
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint32_t k2_m1 = static_cast<uint32_t>(kF2Tbl.canon257_to_k2[k]) - 1u;
            const uint8_t* ck_lo = C_lo + static_cast<size_t>(k) * Wgh;
            const uint8_t* ck_hi = C_hi + static_cast<size_t>(k) * Wgh;
            for (uint32_t g = 0u; g < cur_g; ++g) {
                const uint32_t pidx = (k1_0 + g) * 256u + k2_m1;
                memcpy(spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + row) * half,
                       ck_lo + static_cast<size_t>(g) * half, half);
                memcpy(spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + cnt + row) * half,
                       ck_hi + static_cast<size_t>(g) * half, half);
            }
        }
    }
}

// Inverse primitive-only Split-(lo, hi) Good-Thomas DFT-4369 + CRT spanning-tree Phi_4369 reduction!
void dft4369_split_inv_and_store_row(const lynx_internal::KernelTable& kt,
                                     const uint8_t*                    spec_buf,
                                     uint8_t*                          grid,
                                     uint8_t*                          aux,
                                     uint32_t                          cnt,
                                     uint32_t                          row,
                                     uint32_t                          G,
                                     size_t                            subpacket_bytes,
                                     size_t                            off,
                                     size_t                            len,
                                     bool                              is_odd_tail,
                                     uint8_t*                          staged_out) noexcept {
    const size_t half = len >> 1u;
    const size_t row257_h = 257u * half;
    uint8_t* grid_lo = grid;
    uint8_t* grid_hi = grid + 4369u * half;

    // 1. 16 row 257-point split LowerTri256 DFTs (n1 = 1..16, in[0] == 0!) into grid[1..16].
    alignas(64) uint8_t out0_lo[2048u];
    alignas(64) uint8_t out0_hi[2048u];
    for (uint32_t n1_0 = 0u; n1_0 < 16u; n1_0 += G) {
        const uint32_t cur_g = (16u - n1_0 < G) ? (16u - n1_0) : G;
        const size_t Wgh = static_cast<size_t>(cur_g) * half;
        const size_t blk256 = 256u * Wgh;
        uint8_t* A_lo = aux + 0u * blk256;
        uint8_t* A_hi = aux + 1u * blk256;

        for (uint32_t g = 0u; g < cur_g; ++g) {
            const uint32_t row_base = (n1_0 + g) * 256u;
            for (uint32_t m = 0u; m < 256u; ++m) {
                const uint32_t pidx = row_base + (static_cast<uint32_t>(kF2Tbl.g257_inv[m]) - 1u);
                memcpy(A_lo + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half,
                       spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + row) * half, half);
                memcpy(A_hi + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half,
                       spec_buf + (static_cast<size_t>(pidx) * 2u * cnt + cnt + row) * half, half);
            }
        }
        dft257_split_rader_core(kt, aux, nullptr, nullptr, out0_lo, out0_hi, Wgh);

        const uint8_t* C_lo = aux + 0u * blk256;
        const uint8_t* C_hi = aux + 2u * blk256;
        for (uint32_t g = 0u; g < cur_g; ++g) {
            const size_t rpos = static_cast<size_t>(n1_0 + 1u + g) * row257_h;
            memcpy(grid_lo + rpos, out0_lo + static_cast<size_t>(g) * half, half);
            memcpy(grid_hi + rpos, out0_hi + static_cast<size_t>(g) * half, half);
        }
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint32_t k2 = kF2Tbl.canon257_to_k2[k];
            const uint8_t* ck_lo = C_lo + static_cast<size_t>(k) * Wgh;
            const uint8_t* ck_hi = C_hi + static_cast<size_t>(k) * Wgh;
            for (uint32_t g = 0u; g < cur_g; ++g) {
                const size_t pos = static_cast<size_t>(n1_0 + 1u + g) * row257_h +
                                   static_cast<size_t>(k2) * half;
                memcpy(grid_lo + pos, ck_lo + static_cast<size_t>(g) * half, half);
                memcpy(grid_hi + pos, ck_hi + static_cast<size_t>(g) * half, half);
            }
        }
    }

    // 2. 257 column 17-point DFTs (17 x 16, n1=0 is zero!) via 3-way GF(2^8) in 16-col tiles.
    for (uint32_t k2_0 = 0u; k2_0 < 257u; k2_0 += 16u) {
        const uint32_t tcols = (257u - k2_0 < 16u) ? (257u - k2_0) : 16u;
        const size_t th = static_cast<size_t>(tcols) * half;
        uint8_t* tmp01    = aux;
        uint8_t* out_lo_b = tmp01 + 16u * th;
        uint8_t* out_hi_b = out_lo_b + 17u * th;

        const uint8_t* in_lo[16];
        const uint8_t* in_hi[16];
        const uint8_t* in_01[16];
        for (uint32_t n1i = 0u; n1i < 16u; ++n1i) {
            const size_t pos = static_cast<size_t>(n1i + 1u) * row257_h + static_cast<size_t>(k2_0) * half;
            in_lo[n1i] = grid_lo + pos;
            in_hi[n1i] = grid_hi + pos;
            uint8_t* s = tmp01 + static_cast<size_t>(n1i) * th;
            kt.xor_diff(in_lo[n1i], in_hi[n1i], s, th);
            in_01[n1i] = s;
        }
        uint8_t* out_lo[17];
        uint8_t* out_hi[17];
        for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
            out_lo[k1] = out_lo_b + static_cast<size_t>(k1) * th;
            out_hi[k1] = out_hi_b + static_cast<size_t>(k1) * th;
        }
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_in16_m0,  17u, 16u, in_lo, out_hi, th, false);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_in16_m1b, 17u, 16u, in_hi, out_lo, th, false);
        kt.xor_acc(out_lo_b, out_hi_b, 17u * th);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_in16_m01, 17u, 16u, in_01, out_hi, th, true);

        for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
            const size_t pos = static_cast<size_t>(k1) * row257_h + static_cast<size_t>(k2_0) * half;
            memcpy(grid_lo + pos, out_lo[k1], th);
            memcpy(grid_hi + pos, out_hi[k1], th);
        }
    }

    // 3. 273-edge CRT spanning-tree Phi_4369 reduction on split (lo, hi) + ONCE re-interleave!
    uint8_t* val_lo = aux;
    uint8_t* val_hi = val_lo + 274u * half;
    memset(val_lo, 0, half);
    memset(val_hi, 0, half);
    for (uint32_t e = 0u; e < 273u; ++e) {
        const uint32_t par = kF2Tbl.crt4369_edge_par[e];
        const uint32_t ch  = kF2Tbl.crt4369_edge_ch[e];
        const uint32_t u   = kF2Tbl.crt4369_edge_u[e];
        const size_t slot  = static_cast<size_t>(kF2Tbl.rev_crt4369_slot[u]) * half;
        const uint8_t* pu_lo = grid_lo + slot;
        const uint8_t* pu_hi = grid_hi + slot;
        if (par == 0u) {
            memcpy(val_lo + static_cast<size_t>(ch) * half, pu_lo, half);
            memcpy(val_hi + static_cast<size_t>(ch) * half, pu_hi, half);
        } else {
            kt.xor_diff(val_lo + static_cast<size_t>(par) * half, pu_lo,
                        val_lo + static_cast<size_t>(ch) * half, half);
            kt.xor_diff(val_hi + static_cast<size_t>(par) * half, pu_hi,
                        val_hi + static_cast<size_t>(ch) * half, half);
        }
    }

    alignas(64) uint8_t t_lo[256u];
    alignas(64) uint8_t t_hi[256u];
    alignas(64) uint8_t inter_buf[512u];
    for (uint32_t u = 0u; u < 4096u; ++u) {
        const uint32_t r17  = u % 17u;
        const uint32_t r257 = 17u + (u % 257u);
        const size_t slot   = static_cast<size_t>(kF2Tbl.rev_crt4369_slot[u]) * half;
        if (r17 == 0u) {
            kt.xor_diff(grid_lo + slot, val_lo + static_cast<size_t>(r257) * half, t_lo, half);
            if (!is_odd_tail) {
                kt.xor_diff(grid_hi + slot, val_hi + static_cast<size_t>(r257) * half, t_hi, half);
            }
        } else {
            kt.xor_diff(grid_lo + slot, val_lo + static_cast<size_t>(r17) * half, t_lo, half);
            kt.xor_acc(t_lo, val_lo + static_cast<size_t>(r257) * half, half);
            if (!is_odd_tail) {
                kt.xor_diff(grid_hi + slot, val_hi + static_cast<size_t>(r17) * half, t_hi, half);
                kt.xor_acc(t_hi, val_hi + static_cast<size_t>(r257) * half, half);
            }
        }
        if (is_odd_tail) {
            staged_out[static_cast<size_t>(u) * subpacket_bytes + off] = t_lo[0];
        } else {
            interleave_u16_split(t_lo, t_hi, inter_buf, half);
            memcpy(staged_out + static_cast<size_t>(u) * subpacket_bytes + off, inter_buf, len);
        }
    }
}

// ============================================================================
// Orbit Inverses & Hoisted Frobenius Expansion
// ============================================================================

bool build_orbit_inverses8_simd(const F2Plan&   plan,
                                const uint32_t* pos,
                                uint32_t        cnt,
                                uint8_t*        inv_orbits,
                                uint8_t*        mat_work) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    uint8_t* mat  = mat_work;
    uint8_t* work = mat_work + mat_stride;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        const uint32_t k0 = plan.orbit_reps[o];
        uint8_t xs[kMaxParity];
        for (uint32_t c = 0u; c < cnt; ++c) {
            xs[c] = gf8_pow(static_cast<uint8_t>(plan.omega), (k0 * pos[c]) % 255u);
            mat[c] = 1u;
        }
        for (uint32_t row = 1u; row < cnt; ++row) {
            for (uint32_t c = 0u; c < cnt; ++c) {
                mat[static_cast<size_t>(row) * cnt + c] =
                    gf8_mul(mat[static_cast<size_t>(row - 1u) * cnt + c], xs[c]);
            }
        }
        if (!gf8_mat_inv(mat, inv_orbits + static_cast<size_t>(o) * mat_stride, cnt, work)) {
            return false;
        }
    }
    return true;
}

bool build_orbit_inverses16_simd(const F2Plan&   plan,
                                 const uint32_t* pos,
                                 uint32_t        cnt,
                                 uint16_t*       inv_orbits,
                                 uint16_t*       mat_work) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    uint16_t* mat  = mat_work;
    uint16_t* work = mat_work + mat_stride;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        const uint32_t k0 = plan.orbit_reps[o];
        uint16_t xs[kMaxParity];
        for (uint32_t c = 0u; c < cnt; ++c) {
            xs[c] = gf16_pow(plan.omega, (k0 * pos[c]) % plan.p);
            mat[c] = 1u;
        }
        for (uint32_t row = 1u; row < cnt; ++row) {
            for (uint32_t c = 0u; c < cnt; ++c) {
                mat[static_cast<size_t>(row) * cnt + c] =
                    gf16_mul(mat[static_cast<size_t>(row - 1u) * cnt + c], xs[c]);
            }
        }
        if (!gf16_mat_inv(mat, inv_orbits + static_cast<size_t>(o) * mat_stride, cnt, work)) {
            return false;
        }
    }
    return true;
}

void expand_orbit_inverses8(const F2Plan&  plan,
                            uint32_t       cnt,
                            const uint8_t* inv_orbits,
                            uint8_t*       inv_all) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        uint32_t k_bin = plan.orbit_reps[o];
        const uint8_t* prev = inv_orbits + static_cast<size_t>(o) * mat_stride;
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t pidx = kF2Tbl.prim255_of_bin[k_bin];
            uint8_t* dst = inv_all + static_cast<size_t>(pidx) * mat_stride;
            if (s == 0u) {
                memcpy(dst, prev, mat_stride);
            } else {
                for (size_t e = 0u; e < mat_stride; ++e) {
                    dst[e] = kF2Tbl.sq8[prev[e]];
                }
            }
            prev = dst;
            k_bin = (k_bin * 2u) % 255u;
        }
    }
}

void expand_orbit_inverses16(const F2Plan&   plan,
                             uint32_t        cnt,
                             const uint16_t* inv_orbits,
                             uint16_t*       inv_all) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    const uint32_t p = plan.p;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        uint32_t k_bin = plan.orbit_reps[o];
        const uint16_t* prev = inv_orbits + static_cast<size_t>(o) * mat_stride;
        for (uint32_t s = 0u; s < 16u; ++s) {
            const uint32_t pidx = (p == 257u)
                ? (k_bin - 1u)
                : (((k_bin % 17u) - 1u) * 256u + ((k_bin % 257u) - 1u));
            uint16_t* dst = inv_all + static_cast<size_t>(pidx) * mat_stride;
            if (s == 0u) {
                memcpy(dst, prev, mat_stride * sizeof(uint16_t));
            } else {
                for (size_t e = 0u; e < mat_stride; ++e) {
                    dst[e] = gf16_sq_fast(prev[e]);
                }
            }
            prev = dst;
            k_bin = (k_bin * 2u) % p;
        }
    }
}

// ============================================================================
// Dynamic Strip & Packing Planner (Strictly inside frozen +0 B ws!)
// ============================================================================

struct F2SolveLayout {
    bool     use_inv_all;
    uint32_t B;
    uint32_t G;
    size_t   chunk;
    void*    mat_buf;
    void*    cur_inv;
    uint8_t* spec_buf;
    uint8_t* work_buf;
    size_t   work_bytes;
};

bool plan_f2_solve_layout(const F2Plan&  plan,
                          uint32_t       cnt,
                          size_t         subpacket_bytes,
                          void*          ws,
                          size_t         ws_bytes,
                          F2SolveLayout* out) noexcept {
    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t c2 = static_cast<size_t>(cnt) * static_cast<size_t>(cnt);
    const size_t inv_orb_bytes = align64(static_cast<size_t>(plan.num_orbits) * c2 * elem_sz);
    const size_t inv_all_bytes = align64(static_cast<size_t>(plan.alpha) * c2 * elem_sz);
    const size_t cur_bytes     = align64(c2 * elem_sz);
    const size_t work_inv_tmp  = align64(2u * c2 * elem_sz);

    // For p=257 at cnt=16, skipping inv_all (128 KiB) unlocks B=8, chunk=64 (W=512 B, half=256 B)!
    const bool want_inv_all = (inv_all_bytes + 256u <= ws_bytes / 5u) ||
                              (plan.p == 255u && inv_all_bytes + 256u <= ws_bytes / 3u);
    const size_t build_tmp_end = (want_inv_all ? inv_all_bytes : 0u) + inv_orb_bytes + work_inv_tmp;
    const bool final_use_inv_all = want_inv_all && (build_tmp_end <= ws_bytes);
    const size_t mat_area = final_use_inv_all ? inv_all_bytes : (inv_orb_bytes + cur_bytes);
    if (inv_orb_bytes + work_inv_tmp > ws_bytes || mat_area + 128u >= ws_bytes) {
        return false;
    }
    const size_t ws_rem = ws_bytes - mat_area;

    uint32_t best_B = 1u;
    uint32_t best_G = 1u;
    size_t   best_chunk = 0u;
    const size_t cap_sub = (plan.field_bits == 16u)
                               ? ((subpacket_bytes + 1u) & ~size_t{1u})
                               : subpacket_bytes;
    const size_t max_chunk = (cap_sub < 256u) ? ((cap_sub >= 2u) ? cap_sub : 2u) : 256u;

    if (plan.p == 255u) {
        // Need: align64(128 * cnt * chunk) + max(510 * B * chunk, cnt * chunk) <= ws_rem (B <= 8).
        static constexpr uint32_t kBs[4] = {4u, 8u, 2u, 1u};
        static constexpr size_t   kCs[7] = {256u, 192u, 128u, 64u, 32u, 16u, 8u};
        for (uint32_t bi = 0u; bi < 4u && best_chunk == 0u; ++bi) {
            const uint32_t B = (kBs[bi] < cnt) ? kBs[bi] : cnt;
            for (uint32_t ci = 0u; ci < 7u; ++ci) {
                size_t ch = kCs[ci];
                if (ch > max_chunk && ci + 1u < 7u && kCs[ci + 1u] >= max_chunk) continue;
                if (ch > max_chunk) ch = max_chunk;
                const size_t spec_need = align64(128u * static_cast<size_t>(cnt) * ch);
                const size_t work_need = 510u * static_cast<size_t>(B) * ch;
                if (spec_need + work_need <= ws_rem) {
                    best_B = B;
                    best_chunk = ch;
                    break;
                }
            }
        }
        if (best_chunk == 0u) {
            best_B = 1u;
            const size_t denom = 128u * static_cast<size_t>(cnt) + 510u;
            best_chunk = (ws_rem > 64u) ? ((ws_rem - 64u) / denom) : 0u;
            while (best_chunk > 0u &&
                   align64(128u * static_cast<size_t>(cnt) * best_chunk) + 510u * best_chunk > ws_rem) {
                --best_chunk;
            }
            if (best_chunk == 0u) return false;
        }
    } else if (plan.p == 257u) {
        // Split LowerTri256 needs `513 * B * ch` AND `solve_bin_gf16_split_3way` needs
        // `3 * cnt * (ch >> 1) + 3 * cnt^2` inside `lo.work_buf` (with `B * (ch >> 1) <= 2048`)!
        static constexpr uint32_t kBs[4] = {8u, 4u, 2u, 1u};
        static constexpr size_t   kCs[8] = {192u, 128u, 64u, 48u, 32u, 16u, 8u, 4u};
        for (uint32_t bi = 0u; bi < 4u && best_chunk == 0u; ++bi) {
            const uint32_t B = (kBs[bi] < cnt) ? kBs[bi] : cnt;
            for (uint32_t ci = 0u; ci < 8u; ++ci) {
                size_t ch = kCs[ci];
                if (ch > max_chunk && ci + 1u < 8u && kCs[ci + 1u] >= max_chunk) continue;
                if (ch > max_chunk) ch = (max_chunk + 1u) & ~size_t{1u};
                if ((static_cast<size_t>(B) * (ch >> 1u)) > 2048u) continue;
                const size_t spec_need  = align64(256u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = kDft257SplitWorkStrips * static_cast<size_t>(B) * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * (ch >> 1u) + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    best_B = B;
                    best_chunk = ch;
                    break;
                }
            }
        }
        if (best_chunk == 0u) {
            best_B = 1u;
            const size_t denom_x = 256u * static_cast<size_t>(cnt) + kDft257SplitWorkStrips;
            size_t ch = ((ws_rem > 64u) ? ((ws_rem - 64u) / denom_x) : 0u) & ~size_t{1u};
            if (ws_rem > 3u * c2 + 64u) {
                const size_t denom_s = 256u * static_cast<size_t>(cnt) + 2u * static_cast<size_t>(cnt);
                const size_t ch_s = ((ws_rem - 3u * c2 - 64u) / denom_s) & ~size_t{1u};
                if (ch_s < ch) ch = ch_s;
            } else {
                ch = 0u;
            }
            if (ch > 256u) ch = 256u;
            while (ch >= 2u) {
                const size_t spec_need  = align64(256u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = kDft257SplitWorkStrips * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * (ch >> 1u) + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    break;
                }
                ch -= 2u;
            }
            if (ch < 2u) return false;
            best_chunk = ch;
        }
    } else {
        // p == 4369: B = 1, G in {16, 8, 4, 2, 1}, aux needs max(4369, 512 * G) * ch AND
        // `solve_bin_gf16_split_3way` needs `3 * cnt * (ch >> 1) + 3 * cnt^2` inside `lo.work_buf`!
        // Stack in0/out0 cap: G * (ch/2) <= 2048; t_lo/t_hi cap: ch <= 256!
        best_B = 1u;
        static constexpr size_t   kCs[7] = {128u, 64u, 48u, 32u, 16u, 8u, 4u};
        static constexpr uint32_t kGs[5] = {16u, 8u, 4u, 2u, 1u};
        for (uint32_t ci = 0u; ci < 7u && best_chunk == 0u; ++ci) {
            size_t ch = kCs[ci];
            if (ch > max_chunk && ci + 1u < 7u && kCs[ci + 1u] >= max_chunk) continue;
            if (ch > max_chunk) ch = (max_chunk + 1u) & ~size_t{1u};
            for (uint32_t gi = 0u; gi < 5u; ++gi) {
                const uint32_t G = kGs[gi];
                if (static_cast<size_t>(G) * (ch >> 1u) > 2048u) continue;
                const size_t aux_s = (512u * static_cast<size_t>(G) > 4369u)
                                         ? (512u * static_cast<size_t>(G))
                                         : size_t{4369u};
                const size_t spec_need  = align64(4096u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = (4369u + aux_s) * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * (ch >> 1u) + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    best_G = G;
                    best_chunk = ch;
                    break;
                }
            }
        }
        if (best_chunk == 0u) {
            best_G = 1u;
            const size_t denom_x = 4096u * static_cast<size_t>(cnt) + 4369u + 4369u;
            size_t ch = ((ws_rem > 64u) ? ((ws_rem - 64u) / denom_x) : 0u) & ~size_t{1u};
            if (ws_rem > 3u * c2 + 64u) {
                const size_t denom_s = 4096u * static_cast<size_t>(cnt) + 2u * static_cast<size_t>(cnt);
                const size_t ch_s = ((ws_rem - 3u * c2 - 64u) / denom_s) & ~size_t{1u};
                if (ch_s < ch) ch = ch_s;
            } else {
                ch = 0u;
            }
            if (ch > 256u) ch = 256u;
            while (ch >= 2u) {
                const size_t spec_need  = align64(4096u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = (4369u + 4369u) * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * (ch >> 1u) + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    break;
                }
                ch -= 2u;
            }
            if (ch < 2u) return false;
            best_chunk = ch;
        }
    }

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    out->use_inv_all = final_use_inv_all;
    out->B           = best_B;
    out->G           = best_G;
    out->chunk       = best_chunk;
    out->mat_buf     = ptr;
    if (final_use_inv_all) {
        out->cur_inv = nullptr;
        ptr += inv_all_bytes;
    } else {
        ptr += inv_orb_bytes;
        out->cur_inv = ptr;
        ptr += cur_bytes;
    }
    const size_t spec_bytes = align64(static_cast<size_t>(plan.alpha) * static_cast<size_t>(cnt) * best_chunk);
    out->spec_buf   = ptr;
    ptr += spec_bytes;
    out->work_buf   = ptr;
    out->work_bytes = static_cast<size_t>((static_cast<uint8_t*>(ws) + ws_bytes) - ptr);
    return true;
}

bool init_f2_solve_inverses(const F2Plan&   plan,
                            const uint32_t* pos,
                            uint32_t        cnt,
                            F2SolveLayout*  lo,
                            void*           ws) noexcept {
    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t c2 = static_cast<size_t>(cnt) * static_cast<size_t>(cnt);
    const size_t inv_orb_bytes = align64(static_cast<size_t>(plan.num_orbits) * c2 * elem_sz);
    const size_t inv_all_bytes = align64(static_cast<size_t>(plan.alpha) * c2 * elem_sz);

    uint8_t* base = static_cast<uint8_t*>(ws);
    void* orb_tmp = lo->use_inv_all ? static_cast<void*>(base + inv_all_bytes) : lo->mat_buf;
    void* mat_tmp = static_cast<uint8_t*>(orb_tmp) + inv_orb_bytes;

    if (plan.field_bits == 8u) {
        if (!build_orbit_inverses8_simd(plan, pos, cnt,
                                        static_cast<uint8_t*>(orb_tmp),
                                        static_cast<uint8_t*>(mat_tmp))) {
            return false;
        }
        if (lo->use_inv_all) {
            expand_orbit_inverses8(plan, cnt,
                                   static_cast<const uint8_t*>(orb_tmp),
                                   static_cast<uint8_t*>(lo->mat_buf));
        }
    } else {
        uint16_t* orb_u16 = start_u16_array(orb_tmp, static_cast<size_t>(plan.num_orbits) * c2);
        uint16_t* mat_u16 = start_u16_array(mat_tmp, 2u * c2);
        if (!build_orbit_inverses16_simd(plan, pos, cnt, orb_u16, mat_u16)) {
            return false;
        }
        if (lo->use_inv_all) {
            uint16_t* all_u16 = start_u16_array(lo->mat_buf, static_cast<size_t>(plan.alpha) * c2);
            expand_orbit_inverses16(plan, cnt, orb_u16, all_u16);
            lo->mat_buf = static_cast<void*>(all_u16);
        } else {
            lo->mat_buf = static_cast<void*>(orb_u16);
            // Start cur_inv `uint16_t[c2]` lifetime AFTER `mat_tmp` (same address) is finished.
            lo->cur_inv = static_cast<void*>(start_u16_array(mat_tmp, c2));
        }
    }
    return true;
}

// Compute primitive-bin spectral syndromes for rows `0..cnt-1` at byte strip `[off, off+len)`:
//   - p=255:       spec_buf[(prim_idx * cnt + row) * len]
//   - p=257, 4369: spec_buf[(prim_idx * 2 * cnt + row) * half]       (lo plane)
//                  spec_buf[(prim_idx * 2 * cnt + cnt + row) * half] (hi plane)
void compute_primitive_syndromes_f2(const F2Plan&                     plan,
                                    const lynx_internal::KernelTable& kt,
                                    const uint8_t* const*             shards,
                                    const uint8_t*                    is_erased,
                                    uint32_t                          cnt,
                                    size_t                            subpacket_bytes,
                                    size_t                            off,
                                    size_t                            len,
                                    bool                              is_odd_tail,
                                    const F2SolveLayout&              lo) noexcept {
    if (plan.p == 255u) {
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            const size_t W = static_cast<size_t>(cur_b) * len;
            uint8_t* grid = lo.work_buf;
            uint8_t* tmp  = lo.work_buf + 255u * W;
            if (cur_b == 1u && len == subpacket_bytes) {
                accumulate_row_natural_f2(plan, kt, shards, is_erased, r0,
                                          subpacket_bytes, off, len, false, tmp);
                for (uint32_t u = 0u; u < 255u; ++u) {
                    memcpy(grid + static_cast<size_t>(kF2Tbl.crt255_slot[u]) * len,
                           tmp + static_cast<size_t>(u) * len, len);
                }
            } else {
                accumulate_rows_255_jouter(plan, kt, shards, is_erased, r0, cur_b,
                                           subpacket_bytes, off, len, grid);
            }
            dft255_prim_fwd_packed(kt, grid, tmp, lo.spec_buf, cnt, r0, cur_b, len);
        }
    } else if (plan.p == 257u) {
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            dft257_split_fwd_batch(plan, kt, shards, is_erased, lo.work_buf, lo.spec_buf,
                                   cnt, r0, cur_b, subpacket_bytes, off, len, is_odd_tail);
        }
    } else {
        uint8_t* grid = lo.work_buf;
        uint8_t* aux  = lo.work_buf + 4369u * len;
        for (uint32_t row = 0u; row < cnt; ++row) {
            dft4369_split_fwd_row(plan, kt, shards, is_erased, grid, aux, lo.spec_buf,
                                  cnt, row, lo.G, subpacket_bytes, off, len, is_odd_tail);
        }
    }
}

// Apply a GF(2^16) cnt x cnt matrix `M` to split-(lo, hi) `bin_lo/bin_hi` IN-PLACE via 3-way GF(2^8)!
// `scratch` requires `3 * cnt * half + 3 * cnt * cnt` bytes (uses dead `lo.work_buf` -> 0 stack!).
void solve_bin_gf16_split_3way(const lynx_internal::KernelTable& kt,
                               const uint16_t*                   M,
                               uint32_t                          cnt,
                               uint8_t*                          bin_lo,
                               uint8_t*                          bin_hi,
                               size_t                            half,
                               uint8_t*                          scratch) noexcept {
    const size_t c2 = static_cast<size_t>(cnt) * cnt;
    const size_t ch = static_cast<size_t>(cnt) * half;
    uint8_t* out_lo = scratch;
    uint8_t* out_hi = out_lo + ch;
    uint8_t* in_01  = out_hi + ch;
    uint8_t* M0     = in_01  + ch;
    uint8_t* M1b    = M0     + c2;
    uint8_t* M01    = M1b    + c2;

    for (size_t e = 0u; e < c2; ++e) {
        const uint16_t v = M[e];
        const uint8_t v0 = static_cast<uint8_t>(v & 0xFFu);
        const uint8_t v1 = static_cast<uint8_t>(v >> 8u);
        M0[e]  = v0;
        M1b[e] = kF2Tbl.x20[v1];
        M01[e] = static_cast<uint8_t>(v0 ^ v1);
    }

    kt.xor_diff(bin_lo, bin_hi, in_01, ch);

    const uint8_t* p_lo[kMaxParity];
    const uint8_t* p_hi[kMaxParity];
    const uint8_t* p_01[kMaxParity];
    uint8_t* o_lo[kMaxParity];
    uint8_t* o_hi[kMaxParity];
    for (uint32_t r = 0u; r < cnt; ++r) {
        const size_t ro = static_cast<size_t>(r) * half;
        p_lo[r] = bin_lo + ro;
        p_hi[r] = bin_hi + ro;
        p_01[r] = in_01  + ro;
        o_lo[r] = out_lo + ro;
        o_hi[r] = out_hi + ro;
    }

    kt.gf8_mul_add_batch(M0,  cnt, cnt, p_lo, o_hi, half, false);
    kt.gf8_mul_add_batch(M1b, cnt, cnt, p_hi, o_lo, half, false);
    kt.xor_acc(out_lo, out_hi, ch);
    kt.gf8_mul_add_batch(M01, cnt, cnt, p_01, o_hi, half, true);

    memcpy(bin_lo, out_lo, ch);
    memcpy(bin_hi, out_hi, ch);
}

void solve_erasure_strip_f2(const F2Plan&                     plan,
                            const lynx_internal::KernelTable& kt,
                            const uint8_t* const*             shards,
                            const uint8_t*                    is_erased,
                            uint32_t                          cnt,
                            size_t                            subpacket_bytes,
                            size_t                            off,
                            size_t                            len,
                            bool                              is_odd_tail,
                            const F2SolveLayout&              lo,
                            uint8_t* const*                   staged_outs) noexcept {
    // 1. Forward primitive-only DFT into lo.spec_buf.
    compute_primitive_syndromes_f2(plan, kt, shards, is_erased, cnt,
                                   subpacket_bytes, off, len, is_odd_tail, lo);

    // 2. In-place spectral cnt x cnt solve across all `plan.alpha` primitive bins!
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    const size_t bin_bytes  = static_cast<size_t>(cnt) * len;

    if (plan.field_bits == 8u) {
        uint8_t* tmp_k = lo.work_buf;
        const uint8_t* in_k[kMaxParity];
        uint8_t* out_k[kMaxParity];
        for (uint32_t r = 0u; r < cnt; ++r) {
            out_k[r] = tmp_k + static_cast<size_t>(r) * len;
        }
        if (lo.use_inv_all) {
            const uint8_t* inv_all = static_cast<const uint8_t*>(lo.mat_buf);
            for (uint32_t pidx = 0u; pidx < plan.alpha; ++pidx) {
                uint8_t* bin_ptr = lo.spec_buf + static_cast<size_t>(pidx) * bin_bytes;
                for (uint32_t r = 0u; r < cnt; ++r) {
                    in_k[r] = bin_ptr + static_cast<size_t>(r) * len;
                }
                kt.gf8_mul_add_batch(inv_all + static_cast<size_t>(pidx) * mat_stride,
                                     cnt, cnt, in_k, out_k, len, false);
                memcpy(bin_ptr, tmp_k, bin_bytes);
            }
        } else {
            const uint8_t* inv_orbits = static_cast<const uint8_t*>(lo.mat_buf);
            uint8_t* cur_inv = static_cast<uint8_t*>(lo.cur_inv);
            for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
                memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * mat_stride, mat_stride);
                uint32_t k_bin = plan.orbit_reps[o];
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const uint32_t pidx = kF2Tbl.prim255_of_bin[k_bin];
                    uint8_t* bin_ptr = lo.spec_buf + static_cast<size_t>(pidx) * bin_bytes;
                    for (uint32_t r = 0u; r < cnt; ++r) {
                        in_k[r] = bin_ptr + static_cast<size_t>(r) * len;
                    }
                    kt.gf8_mul_add_batch(cur_inv, cnt, cnt, in_k, out_k, len, false);
                    memcpy(bin_ptr, tmp_k, bin_bytes);
                    if (s + 1u < 8u) {
                        for (size_t e = 0u; e < mat_stride; ++e) {
                            cur_inv[e] = kF2Tbl.sq8[cur_inv[e]];
                        }
                        k_bin = (k_bin * 2u) % 255u;
                    }
                }
            }
        }
    } else {
        const size_t half = len >> 1u;
        const size_t ch   = static_cast<size_t>(cnt) * half;
        if (lo.use_inv_all) {
            const uint16_t* inv_all = static_cast<const uint16_t*>(lo.mat_buf);
            for (uint32_t pidx = 0u; pidx < plan.alpha; ++pidx) {
                uint8_t* bin_lo = lo.spec_buf + static_cast<size_t>(pidx) * (2u * ch);
                uint8_t* bin_hi = bin_lo + ch;
                solve_bin_gf16_split_3way(kt, inv_all + static_cast<size_t>(pidx) * mat_stride,
                                          cnt, bin_lo, bin_hi, half, lo.work_buf);
            }
        } else {
            const uint16_t* inv_orbits = static_cast<const uint16_t*>(lo.mat_buf);
            uint16_t* cur_inv = static_cast<uint16_t*>(lo.cur_inv);
            const uint32_t p = plan.p;
            for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
                memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * mat_stride,
                       mat_stride * sizeof(uint16_t));
                uint32_t k_bin = plan.orbit_reps[o];
                for (uint32_t s = 0u; s < 16u; ++s) {
                    const uint32_t pidx = (p == 257u)
                        ? (k_bin - 1u)
                        : (((k_bin % 17u) - 1u) * 256u + ((k_bin % 257u) - 1u));
                    uint8_t* bin_lo = lo.spec_buf + static_cast<size_t>(pidx) * (2u * ch);
                    uint8_t* bin_hi = bin_lo + ch;
                    solve_bin_gf16_split_3way(kt, cur_inv, cnt, bin_lo, bin_hi, half, lo.work_buf);
                    if (s + 1u < 16u) {
                        for (size_t e = 0u; e < mat_stride; ++e) {
                            cur_inv[e] = gf16_sq_fast(cur_inv[e]);
                        }
                        k_bin = (k_bin * 2u) % p;
                    }
                }
            }
        }
    }

    // 3. Inverse primitive-only DFT + fused reversal + fast Phi_p reduction -> staged_outs!
    if (plan.p == 255u) {
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            const size_t W = static_cast<size_t>(cur_b) * len;
            dft255_prim_inv_and_store_packed(kt, lo.spec_buf,
                                             lo.work_buf, lo.work_buf + 255u * W,
                                             cnt, r0, cur_b,
                                             subpacket_bytes, off, len, staged_outs);
        }
    } else if (plan.p == 257u) {
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            dft257_split_inv_and_store_batch(kt, lo.spec_buf, lo.work_buf,
                                             cnt, r0, cur_b,
                                             subpacket_bytes, off, len, is_odd_tail, staged_outs);
        }
    } else {
        uint8_t* grid = lo.work_buf;
        uint8_t* aux  = lo.work_buf + 4369u * len;
        for (uint32_t row = 0u; row < cnt; ++row) {
            dft4369_split_inv_and_store_row(kt, lo.spec_buf, grid, aux,
                                            cnt, row, lo.G,
                                            subpacket_bytes, off, len, is_odd_tail,
                                            staged_outs[row]);
        }
    }
}

// ============================================================================
// Fast CRT Zero-Check Verifiers (p=255, p=257, p=4369; stack < 13 KiB)
// ============================================================================

inline bool is_all_zero(const uint8_t* buf, size_t len) noexcept {
    uint8_t acc = 0u;
    for (size_t i = 0u; i < len; ++i) {
        acc = static_cast<uint8_t>(acc | buf[i]);
    }
    return acc == 0u;
}

LynxResult verify_row0_streaming(const F2Plan&                     plan,
                                 const lynx_internal::KernelTable& kt,
                                 const uint8_t* const*             shards,
                                 size_t                            subpacket_bytes) noexcept {
    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    static constexpr size_t kTile = 4096u;
    alignas(64) uint8_t acc_buf[kTile];
    const uint8_t* srcs[kXorBatchMax];

    for (size_t off = 0u; off < shard_bytes; off += kTile) {
        const size_t len = (shard_bytes - off < kTile) ? (shard_bytes - off) : kTile;
        bool acc = false;
        for (uint32_t j0 = 0u; j0 < plan.n; j0 += kXorBatchMax) {
            const uint32_t lim = (plan.n - j0 < kXorBatchMax) ? (plan.n - j0) : kXorBatchMax;
            for (uint32_t bi = 0u; bi < lim; ++bi) {
                srcs[bi] = shards[j0 + bi] + off;
            }
            xor_streams_into(kt, acc_buf, srcs, lim, len, acc);
            acc = true;
        }
        if (!is_all_zero(acc_buf, len)) {
            return LYNX_INTEGRITY_FAILURE;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult verify_rows_255(const F2Plan&                     plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    uint8_t none_erased[kMaxNodes];
    memset(none_erased, 0, sizeof(none_erased));

    static constexpr size_t kStackChunk = 32u;
    alignas(64) uint8_t stack_buf[255u * kStackChunk];
    uint8_t* buf = stack_buf;
    size_t chunk = kStackChunk;
    if (ws != nullptr && ws_bytes >= 255u * 64u) {
        buf = static_cast<uint8_t*>(ws);
        chunk = ws_bytes / 255u;
        if (chunk > subpacket_bytes) chunk = subpacket_bytes;
        if (chunk > 2048u) chunk = 2048u;
    } else if (chunk > subpacket_bytes) {
        chunk = subpacket_bytes;
    }

    alignas(64) uint8_t c0_buf[2048u];
    alignas(64) uint8_t ci_buf[2048u];

    for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
        const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
        for (uint32_t row = 1u; row < plan.r; ++row) {
            accumulate_row_natural_f2(plan, kt, shards, none_erased, row,
                                      subpacket_bytes, off, len, false, buf);
            for (uint32_t i3 = 1u; i3 < 3u; ++i3) {
                for (uint32_t i5 = 1u; i5 < 5u; ++i5) {
                    const uint8_t* p0[4] = {
                        buf + static_cast<size_t>((85u * i3 + 51u * i5) % 255u) * len,
                        buf + static_cast<size_t>((51u * i5) % 255u) * len,
                        buf + static_cast<size_t>((85u * i3) % 255u) * len,
                        buf
                    };
                    kt.xor_multi_region(c0_buf, p0, 4u, len, false);
                    for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
                        const uint32_t s17 = (120u * i17) % 255u;
                        const uint8_t* pi[4] = {
                            buf + static_cast<size_t>((85u * i3 + 51u * i5 + s17) % 255u) * len,
                            buf + static_cast<size_t>((51u * i5 + s17) % 255u) * len,
                            buf + static_cast<size_t>((85u * i3 + s17) % 255u) * len,
                            buf + static_cast<size_t>(s17) * len
                        };
                        kt.xor_multi_region(ci_buf, pi, 4u, len, false);
                        if (memcmp(ci_buf, c0_buf, len) != 0) {
                            return LYNX_INTEGRITY_FAILURE;
                        }
                    }
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult verify_rows_257(const F2Plan&                     plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    uint8_t none_erased[kMaxNodes];
    memset(none_erased, 0, sizeof(none_erased));

    static constexpr size_t kStackChunk = 32u;
    alignas(64) uint8_t stack_buf[257u * kStackChunk];
    uint8_t* buf = stack_buf;
    size_t chunk = kStackChunk;
    if (ws != nullptr && ws_bytes >= 257u * 64u) {
        buf = static_cast<uint8_t*>(ws);
        chunk = ws_bytes / 257u;
        if (chunk > subpacket_bytes) chunk = subpacket_bytes;
        if (chunk > 2048u) chunk = 2048u;
    } else if (chunk > subpacket_bytes) {
        chunk = subpacket_bytes;
    }

    for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
        const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
        for (uint32_t row = 1u; row < plan.r; ++row) {
            accumulate_row_natural_f2(plan, kt, shards, none_erased, row,
                                      subpacket_bytes, off, len, false, buf);
            for (uint32_t u = 1u; u < 257u; ++u) {
                if (memcmp(buf + static_cast<size_t>(u) * len, buf, len) != 0) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

void eval_coeff_4369(const F2Plan&                     plan,
                     const lynx_internal::KernelTable& kt,
                     const uint8_t* const*             shards,
                     const uint32_t*                   shifts,
                     uint32_t                          dst_u,
                     size_t                            subpacket_bytes,
                     size_t                            off,
                     size_t                            len,
                     uint8_t*                          out) noexcept {
    const uint8_t* srcs[kXorBatchMax];
    bool acc = false;
    uint32_t b_cnt = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        const uint32_t sh = shifts[j];
        const uint32_t u = (dst_u >= sh) ? (dst_u - sh) : (dst_u + 4369u - sh);
        if (u < 4096u) {
            srcs[b_cnt++] = shards[j] + static_cast<size_t>(u) * subpacket_bytes + off;
            if (b_cnt == kXorBatchMax) {
                kt.xor_multi_region(out, srcs, b_cnt, len, acc);
                acc = true;
                b_cnt = 0u;
            }
        }
    }
    if (b_cnt > 0u) {
        xor_streams_into(kt, out, srcs, b_cnt, len, acc);
        acc = true;
    }
    if (!acc) {
        memset(out, 0, len);
    }
}

LynxResult verify_rows_4369(const F2Plan&                     plan,
                            const lynx_internal::KernelTable& kt,
                            const uint8_t* const*             shards,
                            size_t                            subpacket_bytes,
                            void*                             ws,
                            size_t                            ws_bytes) noexcept {
    if (ws != nullptr && ws_bytes >= 4369u * 32u) {
        uint8_t none_erased[kMaxNodes];
        memset(none_erased, 0, sizeof(none_erased));
        uint8_t* buf = static_cast<uint8_t*>(ws);
        size_t chunk = ws_bytes / 4369u;
        if (chunk > subpacket_bytes) chunk = subpacket_bytes;
        if (chunk > 512u) chunk = 512u;

        alignas(64) uint8_t row_xor[512u];
        alignas(64) uint8_t tmp_xor[512u];

        for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
            const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
            for (uint32_t row = 1u; row < plan.r; ++row) {
                accumulate_row_natural_f2(plan, kt, shards, none_erased, row,
                                          subpacket_bytes, off, len, false, buf);
                const uint8_t* a00 = buf;
                for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
                    const uint32_t idx_i0 = (2313u * i17) % 4369u;
                    kt.xor_diff(buf + static_cast<size_t>(idx_i0) * len, a00, row_xor, len);
                    for (uint32_t i257 = 1u; i257 < 257u; ++i257) {
                        const uint32_t idx_0j = (2057u * i257) % 4369u;
                        const uint32_t idx_ij = (idx_i0 + idx_0j >= 4369u)
                                                    ? (idx_i0 + idx_0j - 4369u)
                                                    : (idx_i0 + idx_0j);
                        kt.xor_diff(buf + static_cast<size_t>(idx_ij) * len,
                                    buf + static_cast<size_t>(idx_0j) * len,
                                    tmp_xor, len);
                        if (memcmp(tmp_xor, row_xor, len) != 0) {
                            return LYNX_INTEGRITY_FAILURE;
                        }
                    }
                }
            }
        }
        return LYNX_SUCCESS;
    }

    static constexpr size_t kChunk = 256u;
    alignas(64) uint8_t row0[17u * kChunk];
    alignas(64) uint8_t a_0j[kChunk];
    alignas(64) uint8_t a_ij[kChunk];
    uint32_t shifts[kMaxNodes];

    for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
        const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
        for (uint32_t row = 1u; row < plan.r; ++row) {
            for (uint32_t j = 0u; j < plan.n; ++j) {
                shifts[j] = (row * j) % 4369u;
            }
            eval_coeff_4369(plan, kt, shards, shifts, 0u, subpacket_bytes, off, len, row0);
            for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
                uint8_t* dst = row0 + static_cast<size_t>(i17) * kChunk;
                eval_coeff_4369(plan, kt, shards, shifts, (2313u * i17) % 4369u,
                                subpacket_bytes, off, len, dst);
                kt.xor_acc(dst, row0, len);
            }
            for (uint32_t i257 = 1u; i257 < 257u; ++i257) {
                const uint32_t idx_0j = (2057u * i257) % 4369u;
                eval_coeff_4369(plan, kt, shards, shifts, idx_0j, subpacket_bytes, off, len, a_0j);
                for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
                    const uint32_t idx_i0 = (2313u * i17) % 4369u;
                    const uint32_t idx_ij = (idx_i0 + idx_0j >= 4369u)
                                                ? (idx_i0 + idx_0j - 4369u)
                                                : (idx_i0 + idx_0j);
                    eval_coeff_4369(plan, kt, shards, shifts, idx_ij, subpacket_bytes, off, len, a_ij);
                    kt.xor_acc(a_ij, a_0j, len);
                    if (memcmp(a_ij, row0 + static_cast<size_t>(i17) * kChunk, len) != 0) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

// ============================================================================
// Ultra-Fast Single-Node Direct Sub-K Repair (Shared Core for 255, 257, 4369)
// ============================================================================

inline const uint8_t* repair_helper_ptr(const uint8_t* const*        shards,
                                        const uint8_t* const* const* helper_subpkts,
                                        uint32_t                     j,
                                        uint32_t                     u,
                                        size_t                       subpacket_bytes,
                                        size_t                       off) noexcept {
    return (shards != nullptr)
               ? (shards[j] + static_cast<size_t>(u) * subpacket_bytes + off)
               : (helper_subpkts[j][u] + off);
}

LynxResult repair_single_257(const F2Plan&                     plan,
                             const lynx_internal::KernelTable& kt,
                             uint32_t                          target,
                             const uint8_t* const*             shards,
                             const uint8_t* const* const*      helper_subpkts,
                             uint8_t*                          target_out,
                             size_t                            subpacket_bytes,
                             uint64_t*                         out_subpackets_read) noexcept {
    uint32_t h_idx[kMaxNodes];
    uint32_t h_d[kMaxNodes];
    uint32_t h_cnt = 0u;
    uint64_t total_read = 0u;
    if (out_subpackets_read != nullptr) {
        uint8_t mask[256];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) continue;
            uint32_t c = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &c);
            total_read += c;
        }
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) continue;
        h_idx[h_cnt] = j;
        h_d[h_cnt] = (j + 257u - target) % 257u;
        ++h_cnt;
    }

    static constexpr size_t kTile = 4096u;
    alignas(64) uint8_t s256_acc[kTile];
    const uint8_t* srcs[kXorBatchMax];

    for (size_t off = 0u; off < subpacket_bytes; off += kTile) {
        const size_t len = (subpacket_bytes - off < kTile) ? (subpacket_bytes - off) : kTile;

        bool s256_acc_init = false;
        for (uint32_t hi = 0u; hi < h_cnt; hi += kXorBatchMax) {
            const uint32_t lim = (h_cnt - hi < kXorBatchMax) ? (h_cnt - hi) : kXorBatchMax;
            for (uint32_t bi = 0u; bi < lim; ++bi) {
                const uint32_t j = h_idx[hi + bi];
                const uint32_t a = 256u - h_d[hi + bi];
                srcs[bi] = repair_helper_ptr(shards, helper_subpkts, j, a, subpacket_bytes, off);
            }
            xor_streams_into(kt, s256_acc, srcs, lim, len, s256_acc_init);
            s256_acc_init = true;
        }
        if (!s256_acc_init) {
            memset(s256_acc, 0, len);
        }

        for (uint32_t b = 0u; b < 256u; ++b) {
            uint8_t* dst = target_out + static_cast<size_t>(b) * subpacket_bytes + off;
            if (!bit_test(plan.is_qr257_bits, b + 1u)) {
                bool acc = false;
                for (uint32_t hi = 0u; hi < h_cnt; hi += kXorBatchMax) {
                    const uint32_t lim = (h_cnt - hi < kXorBatchMax) ? (h_cnt - hi) : kXorBatchMax;
                    for (uint32_t bi = 0u; bi < lim; ++bi) {
                        srcs[bi] = repair_helper_ptr(shards, helper_subpkts,
                                                     h_idx[hi + bi], b, subpacket_bytes, off);
                    }
                    xor_streams_into(kt, dst, srcs, lim, len, acc);
                    acc = true;
                }
                if (!acc) {
                    memset(dst, 0, len);
                }
            } else {
                bool acc = false;
                uint32_t b_cnt = 0u;
                srcs[b_cnt++] = s256_acc;
                for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
                    const uint32_t d = h_d[hi];
                    const uint32_t a = (b >= d) ? (b - d) : (b + 257u - d);
                    if (a < 256u) {
                        srcs[b_cnt++] = repair_helper_ptr(shards, helper_subpkts,
                                                          h_idx[hi], a, subpacket_bytes, off);
                        if (b_cnt == kXorBatchMax) {
                            kt.xor_multi_region(dst, srcs, b_cnt, len, acc);
                            acc = true;
                            b_cnt = 0u;
                        }
                    }
                }
                if (b_cnt > 0u) {
                    xor_streams_into(kt, dst, srcs, b_cnt, len, acc);
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult repair_single_4369(const F2Plan&                     plan,
                              const lynx_internal::KernelTable& kt,
                              uint32_t                          target,
                              const uint8_t* const*             shards,
                              const uint8_t* const* const*      helper_subpkts,
                              const uint8_t* const*             whole_shards,
                              uint8_t*                          target_out,
                              size_t                            subpacket_bytes,
                              void*                             ws,
                              uint64_t*                         out_subpackets_read) noexcept {
    const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
    uint32_t h_idx[kMaxNodes];
    uint32_t h_d[kMaxNodes];
    uint8_t  h_same[kMaxNodes];
    const uint8_t* h_contig_base[kMaxNodes];
    uint32_t h_cnt = 0u;
    uint64_t total_read = 0u;

    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) continue;
        const uint8_t same_par = (((j ^ target) & 1u) == 0u) ? 1u : 0u;
        h_idx[h_cnt]  = j;
        h_d[h_cnt]    = (j + 4369u - target) % 4369u;
        h_same[h_cnt] = same_par;
        // Strict C++20 provenance: ONLY treat a helper as a contiguous `[0, shard_bytes)` object
        // when the caller explicitly passes it via `shards[j]` or `whole_shards[j]` (single
        // contiguous buffer provenance, zero cross-object pointer arithmetic!).
        const uint8_t* cbase = nullptr;
        if (shards != nullptr) {
            cbase = shards[j];
        } else if (same_par != 0u && whole_shards != nullptr && whole_shards[j] != nullptr) {
            cbase = whole_shards[j];
        }
        h_contig_base[h_cnt] = cbase;
        ++h_cnt;
        total_read += (same_par != 0u) ? 4096u : (4096u - (max_a + 1u));
    }

    uint8_t* s_raw = static_cast<uint8_t*>(ws);
    const size_t shard_bytes = static_cast<size_t>(4096u) * subpacket_bytes;
    memset(target_out, 0, shard_bytes);

    static constexpr size_t kValTile = 32u;
    alignas(64) uint8_t val_buf[274u * kValTile];
    alignas(64) uint8_t tmp_out[kValTile];

    // Contiguous same-parity helpers at `len == subpacket_bytes` use contiguous `kt.xor_acc`
    // (into `target_out` + 2-range shift into `s_raw`); scattered / opposite-parity helpers
    // perform 1x-read j-outer accumulation updating both `target_out[u]` and `s_raw[(u+d)%4369]`!
    for (size_t off = 0u; off < subpacket_bytes; off += kF2RepairChunk4369) {
        const size_t len = (subpacket_bytes - off < kF2RepairChunk4369)
                               ? (subpacket_bytes - off)
                               : kF2RepairChunk4369;
        memset(s_raw, 0, static_cast<size_t>(4369u) * len);

        for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
            const uint32_t j = h_idx[hi];
            const uint32_t d = h_d[hi];
            const uint8_t same = h_same[hi];
            const uint8_t* cbase = h_contig_base[hi];

            if (same != 0u && cbase != nullptr && len == subpacket_bytes) {
                // Step A: Update target_out (M slots will be overwritten in Step 3!).
                kt.xor_acc(target_out, cbase, shard_bytes);
                // Step B: Giant 2-range contiguous shift-XOR into s_raw!
                const uint32_t n1 = (4096u <= 4369u - d) ? 4096u : (4369u - d);
                kt.xor_acc(s_raw + static_cast<size_t>(d) * len,
                           cbase, static_cast<size_t>(n1) * len);
                if (n1 < 4096u) {
                    kt.xor_acc(s_raw,
                               cbase + static_cast<size_t>(n1) * len,
                               static_cast<size_t>(4096u - n1) * len);
                }
            } else {
                const uint32_t m_end = target + 2u * max_a;
                for (uint32_t u = 0u; u < 4096u; ++u) {
                    const bool in_m = (u >= target && u <= m_end && (((u - target) & 1u) == 0u));
                    if (same == 0u && in_m) {
                        continue;
                    }
                    const uint8_t* src = (cbase != nullptr)
                                             ? (cbase + static_cast<size_t>(u) * subpacket_bytes + off)
                                             : (helper_subpkts[j][u] + off);
                    if (!in_m) {
                        kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                                   src, len);
                    }
                    const uint32_t du = (u + d >= 4369u) ? (u + d - 4369u) : (u + d);
                    kt.xor_acc(s_raw + static_cast<size_t>(du) * len, src, len);
                }
            }
        }

        // 273-edge CRT spanning-tree reduction ONLY for the <= 2,008 M slots!
        for (size_t sub_off = 0u; sub_off < len; sub_off += kValTile) {
            const size_t slen = (len - sub_off < kValTile) ? (len - sub_off) : kValTile;
            memset(val_buf, 0, slen);
            for (uint32_t e = 0u; e < 273u; ++e) {
                const uint32_t par = kF2Tbl.crt4369_edge_par[e];
                const uint32_t ch  = kF2Tbl.crt4369_edge_ch[e];
                const uint32_t u   = kF2Tbl.crt4369_edge_u[e];
                const uint8_t* pu  = s_raw + static_cast<size_t>(u) * len + sub_off;
                if (par == 0u) {
                    memcpy(val_buf + static_cast<size_t>(ch) * kValTile, pu, slen);
                } else {
                    kt.xor_diff(val_buf + static_cast<size_t>(par) * kValTile,
                                pu,
                                val_buf + static_cast<size_t>(ch) * kValTile,
                                slen);
                }
            }
            for (uint32_t a = 0u; a <= max_a; ++a) {
                const uint32_t u = target + 2u * a;
                const uint32_t r17  = u % 17u;
                const uint32_t r257 = 17u + (u % 257u);
                const uint8_t* pu = s_raw + static_cast<size_t>(u) * len + sub_off;
                uint8_t* dst = target_out + static_cast<size_t>(u) * subpacket_bytes + off + sub_off;
                if (r17 == 0u) {
                    kt.xor_diff(pu, val_buf + static_cast<size_t>(r257) * kValTile, dst, slen);
                } else {
                    kt.xor_diff(pu, val_buf + static_cast<size_t>(r17) * kValTile, tmp_out, slen);
                    kt.xor_diff(tmp_out, val_buf + static_cast<size_t>(r257) * kValTile, dst, slen);
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult repair_single_255(const F2Plan&                     plan,
                             const lynx_internal::KernelTable& kt,
                             uint32_t                          target,
                             const uint8_t* const*             shards,
                             const uint8_t* const* const*      helper_subpkts,
                             uint8_t*                          target_out,
                             size_t                            subpacket_bytes,
                             void*                             ws,
                             uint64_t*                         out_subpackets_read) noexcept {
    uint8_t in_m[128];
    memset(in_m, 0, sizeof(in_m));
    for (uint32_t a = 0u; a < 8u; ++a) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            in_m[15u * a + b] = 1u;
        }
    }

    uint32_t h_idx[kMaxNodes];
    uint32_t h_shift[kMaxNodes];
    uint64_t h_mask_lo[kMaxNodes];
    uint64_t h_mask_hi[kMaxNodes];
    uint32_t h_cnt = 0u;
    uint64_t total_read = 0u;
    uint8_t  mask_tmp[128];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) continue;
        uint32_t c = 0u;
        (void)f2_single_repair_helper_mask(plan, target, j, mask_tmp, &c);
        total_read += c;
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        for (uint32_t u = 0u; u < 64u; ++u) {
            if (mask_tmp[u] != 0u) lo |= (uint64_t{1u} << u);
            if (mask_tmp[64u + u] != 0u) hi |= (uint64_t{1u} << u);
        }
        h_idx[h_cnt]     = j;
        h_shift[h_cnt]   = (15u * ((j + 255u - target) % 255u)) % 255u;
        h_mask_lo[h_cnt] = lo;
        h_mask_hi[h_cnt] = hi;
        ++h_cnt;
    }

    uint64_t m_fused[64][4];
    for (uint32_t r = 0u; r < 64u; ++r) {
        const uint64_t t_lo = plan.p255_tb_inv_lo[r];
        const uint64_t t_hi = plan.p255_tb_inv_hi[r];
        m_fused[r][0] = t_lo;
        m_fused[r][1] = t_hi;
        uint64_t w2 = 0u;
        uint64_t w3 = 0u;
        for (uint32_t col = 0u; col < 127u; ++col) {
            const uint32_t bit = parity64((t_lo & kF2Tbl.r255_col_lo[col]) ^
                                          (t_hi & kF2Tbl.r255_col_hi[col]));
            if (bit != 0u) {
                if (col < 64u) w2 |= (uint64_t{1u} << col);
                else           w3 |= (uint64_t{1u} << (col - 64u));
            }
        }
        m_fused[r][2] = w2;
        m_fused[r][3] = w3;
    }

    uint8_t* s_raw = static_cast<uint8_t*>(ws);
    const uint8_t* srcs[kXorBatchMax];

    // 1x-read j-outer accumulation: each helper subpacket read ONCE into both target_out & s_raw!
    for (size_t off = 0u; off < subpacket_bytes; off += kF2RepairChunk255) {
        const size_t len = (subpacket_bytes - off < kF2RepairChunk255)
                               ? (subpacket_bytes - off)
                               : kF2RepairChunk255;

        for (uint32_t u = 0u; u < 128u; ++u) {
            if (in_m[u] == 0u) {
                memset(target_out + static_cast<size_t>(u) * subpacket_bytes + off, 0, len);
            }
        }
        for (uint32_t u = 0u; u < 255u; ++u) {
            memset(s_raw + static_cast<size_t>(u) * kF2RepairChunk255, 0, len);
        }

        for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
            const uint32_t j = h_idx[hi];
            const uint32_t sh = h_shift[hi];
            const uint64_t mlo = h_mask_lo[hi];
            const uint64_t mhi = h_mask_hi[hi];
            for (uint32_t u = 0u; u < 128u; ++u) {
                const uint64_t mw = (u < 64u) ? mlo : mhi;
                if (((mw >> (u & 63u)) & uint64_t{1u}) == 0u) {
                    continue;
                }
                const uint8_t* src = repair_helper_ptr(shards, helper_subpkts,
                                                       j, u, subpacket_bytes, off);
                if (in_m[u] == 0u) {
                    kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off, src, len);
                }
                const uint32_t du = (u + sh >= 255u) ? (u + sh - 255u) : (u + sh);
                kt.xor_acc(s_raw + static_cast<size_t>(du) * kF2RepairChunk255, src, len);
            }
        }
        for (uint32_t c = 0u; c < 128u; ++c) {
            if (in_m[c] == 0u) {
                kt.xor_acc(s_raw + static_cast<size_t>(c) * kF2RepairChunk255,
                           target_out + static_cast<size_t>(c) * subpacket_bytes + off,
                           len);
            }
        }

        for (uint32_t a = 0u; a < 8u; ++a) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t row_idx = a * 8u + b;
                const uint32_t out_u   = 15u * a + b;
                uint8_t* dst = target_out + static_cast<size_t>(out_u) * subpacket_bytes + off;
                bool acc = false;
                uint32_t b_cnt = 0u;
                for (uint32_t w = 0u; w < 4u; ++w) {
                    const uint64_t bits = m_fused[row_idx][w];
                    if (bits == 0u) continue;
                    const uint32_t base = w * 64u;
                    const uint32_t lim = (w == 3u) ? 63u : 64u;
                    for (uint32_t bit = 0u; bit < lim; ++bit) {
                        if (((bits >> bit) & uint64_t{1u}) != 0u) {
                            srcs[b_cnt++] = s_raw + static_cast<size_t>(base + bit) * kF2RepairChunk255;
                            if (b_cnt == kXorBatchMax) {
                                kt.xor_multi_region(dst, srcs, b_cnt, len, acc);
                                acc = true;
                                b_cnt = 0u;
                            }
                        }
                    }
                }
                if (b_cnt > 0u) {
                    xor_streams_into(kt, dst, srcs, b_cnt, len, acc);
                    acc = true;
                }
                if (!acc) {
                    memset(dst, 0, len);
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult f2_repair_single_core(const F2Plan&                     plan,
                                 const lynx_internal::KernelTable& kt,
                                 uint32_t                          target,
                                 const uint8_t* const*             shards,
                                 const uint8_t* const* const*      helper_subpkts,
                                 const uint8_t* const*             whole_shards,
                                 uint8_t*                          target_out,
                                 size_t                            subpacket_bytes,
                                 void*                             ws,
                                 size_t                            ws_bytes,
                                 uint64_t*                         out_subpackets_read) noexcept {
    if ((plan.p == 255u && plan.r < 16u) || (plan.p != 255u && plan.r < 2u)) {
        return LYNX_UNSUPPORTED;
    }
    const size_t req = f2_simd_repair_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (plan.p == 257u) {
        return repair_single_257(plan, kt, target, shards, helper_subpkts,
                                 target_out, subpacket_bytes, out_subpackets_read);
    }
    if (plan.p == 4369u) {
        return repair_single_4369(plan, kt, target, shards, helper_subpkts, whole_shards,
                                  target_out, subpacket_bytes, ws, out_subpackets_read);
    }
    return repair_single_255(plan, kt, target, shards, helper_subpkts,
                             target_out, subpacket_bytes, ws, out_subpackets_read);
}

} // namespace

// ============================================================================
// Frozen +0 B Workspace Queries
// ============================================================================

size_t f2_simd_encode_ws_bytes(const F2Plan& plan) noexcept {
    return f2_simd_decode_ws_bytes(plan);
}

size_t f2_simd_verify_ws_bytes(const F2Plan& plan) noexcept {
    const size_t vstrip = (plan.p == 4369u) ? 32u : 64u;
    return align64(static_cast<size_t>(plan.p) * vstrip);
}

size_t f2_simd_repair_ws_bytes(const F2Plan& plan) noexcept {
    if (plan.p == 255u) {
        return align64(static_cast<size_t>(255u) * kF2RepairChunk255);
    }
    if (plan.p == 4369u) {
        return align64(static_cast<size_t>(4369u) * kF2RepairChunk4369);
    }
    return align64(64u);
}

size_t f2_simd_decode_ws_bytes(const F2Plan& plan) noexcept {
    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t inv_bytes  = align64(static_cast<size_t>(plan.num_orbits) * r2 * elem_sz);
    const size_t work_bytes = align64(2u * r2 * elem_sz);
    const size_t cur_bytes  = align64(r2 * elem_sz);
    const size_t stride     = f2_dec_strip_bytes(plan);
    const size_t rp_bytes   = align64(static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p) * stride);
    const size_t p_bytes    = align64(static_cast<size_t>(plan.p) * stride);
    const size_t dft_bytes  = align64(f2_dft_work_strips(plan) * stride);
    return inv_bytes + work_bytes + cur_bytes + 2u * rp_bytes + 2u * p_bytes + dft_bytes;
}

// ============================================================================
// Public Internal Entry Points (declared in cyclic_simd_internal.hpp)
// ============================================================================

LynxResult f2_encode_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             data_shards,
                          uint8_t* const*                   parity_shards,
                          size_t                            subpacket_bytes,
                          void*                             ws,
                          size_t                            ws_bytes) noexcept {
    const size_t req = f2_simd_encode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint8_t* all_shards[kMaxNodes];
    uint32_t parity_pos[kMaxParity];
    uint8_t  is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t j = 0u; j < plan.k; ++j) {
        all_shards[j] = data_shards[j];
    }
    for (uint32_t p = 0u; p < plan.r; ++p) {
        all_shards[plan.k + p] = parity_shards[p];
        parity_pos[p] = plan.k + p;
        is_erased[plan.k + p] = 1u;
    }

    F2SolveLayout lo{};
    if (!plan_f2_solve_layout(plan, plan.r, subpacket_bytes, ws, req, &lo)) {
        return LYNX_INTERNAL_ERROR;
    }
    if (!init_f2_solve_inverses(plan, parity_pos, plan.r, &lo, ws)) {
        return LYNX_INTERNAL_ERROR;
    }

    if (plan.field_bits == 8u) {
        for (size_t off = 0u; off < subpacket_bytes; off += lo.chunk) {
            const size_t len = (subpacket_bytes - off < lo.chunk) ? (subpacket_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, all_shards, is_erased, plan.r,
                                   subpacket_bytes, off, len, false, lo, parity_shards);
        }
    } else {
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        for (size_t off = 0u; off < even_bytes; off += lo.chunk) {
            const size_t len = (even_bytes - off < lo.chunk) ? (even_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, all_shards, is_erased, plan.r,
                                   subpacket_bytes, off, len, false, lo, parity_shards);
        }
        if ((subpacket_bytes & 1u) != 0u) {
            solve_erasure_strip_f2(plan, kt, all_shards, is_erased, plan.r,
                                   subpacket_bytes, even_bytes, 2u, true, lo, parity_shards);
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_verify_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             shards,
                          size_t                            subpacket_bytes,
                          void*                             ws,
                          size_t                            ws_bytes) noexcept {
    const LynxResult r0 = verify_row0_streaming(plan, kt, shards, subpacket_bytes);
    if (r0 != LYNX_SUCCESS || plan.r <= 1u) {
        return r0;
    }
    if (plan.p == 255u) {
        return verify_rows_255(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    if (plan.p == 257u) {
        return verify_rows_257(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    return verify_rows_4369(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
}

LynxResult f2_repair_single_subpackets_simd(const F2Plan&                     plan,
                                            const lynx_internal::KernelTable& kt,
                                            uint32_t                          target,
                                            const uint8_t* const* const*      helper_subpkts,
                                            uint8_t*                          target_out,
                                            size_t                            subpacket_bytes,
                                            void*                             ws,
                                            size_t                            ws_bytes,
                                            uint64_t*                         out_subpackets_read,
                                            const uint8_t* const*             whole_shards) noexcept {
    return f2_repair_single_core(plan, kt, target, nullptr, helper_subpkts, whole_shards,
                                 target_out, subpacket_bytes, ws, ws_bytes,
                                 out_subpackets_read);
}

LynxResult f2_repair_single_simd(const F2Plan&                     plan,
                                 const lynx_internal::KernelTable& kt,
                                 uint32_t                          target,
                                 const uint8_t* const*             shards,
                                 uint8_t*                          target_out,
                                 size_t                            subpacket_bytes,
                                 void*                             ws,
                                 size_t                            ws_bytes,
                                 uint64_t*                         out_subpackets_read) noexcept {
    return f2_repair_single_core(plan, kt, target, shards, nullptr, nullptr,
                                 target_out, subpacket_bytes, ws, ws_bytes,
                                 out_subpackets_read);
}

LynxResult f2_decode_erasures_staged_simd(const F2Plan&                     plan,
                                          const lynx_internal::KernelTable& kt,
                                          const uint8_t* const*             shards,
                                          const uint32_t*                   erasure_pos,
                                          uint32_t                          erasure_count,
                                          size_t                            subpacket_bytes,
                                          uint8_t* const*                   staged_outs,
                                          void*                             ws,
                                          size_t                            ws_bytes,
                                          bool                              skip_final_verify) noexcept {
    if (erasure_count == 0u) {
        return skip_final_verify
                   ? LYNX_SUCCESS
                   : f2_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req = f2_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const bool sub_k_ok = (plan.p == 255u) ? (plan.r >= 16u) : (plan.r >= 2u);
    if (erasure_count == 1u && sub_k_ok) {
        const LynxResult rr = f2_repair_single_simd(plan, kt, erasure_pos[0], shards,
                                                    staged_outs[0], subpacket_bytes,
                                                    ws, ws_bytes, nullptr);
        if (rr != LYNX_SUCCESS) {
            return rr;
        }
        if (skip_final_verify) {
            return LYNX_SUCCESS;
        }
        const uint8_t* cand[kMaxNodes];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            cand[j] = shards[j];
        }
        cand[erasure_pos[0]] = staged_outs[0];
        return f2_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
    }

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    F2SolveLayout lo{};
    if (!plan_f2_solve_layout(plan, erasure_count, subpacket_bytes, ws, req, &lo)) {
        return LYNX_INTERNAL_ERROR;
    }
    if (!init_f2_solve_inverses(plan, erasure_pos, erasure_count, &lo, ws)) {
        return LYNX_INTERNAL_ERROR;
    }

    if (plan.field_bits == 8u) {
        for (size_t off = 0u; off < subpacket_bytes; off += lo.chunk) {
            const size_t len = (subpacket_bytes - off < lo.chunk) ? (subpacket_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, shards, is_erased, erasure_count,
                                   subpacket_bytes, off, len, false, lo, staged_outs);
        }
    } else {
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        for (size_t off = 0u; off < even_bytes; off += lo.chunk) {
            const size_t len = (even_bytes - off < lo.chunk) ? (even_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, shards, is_erased, erasure_count,
                                   subpacket_bytes, off, len, false, lo, staged_outs);
        }
        if ((subpacket_bytes & 1u) != 0u) {
            solve_erasure_strip_f2(plan, kt, shards, is_erased, erasure_count,
                                   subpacket_bytes, even_bytes, 2u, true, lo, staged_outs);
        }
    }

    if (skip_final_verify) {
        return LYNX_SUCCESS;
    }

    const uint8_t* cand[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        cand[j] = shards[j];
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        cand[erasure_pos[i]] = staged_outs[i];
    }
    return f2_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
}

LynxResult f2_decode_bdd_staged_simd(const F2Plan&                     plan,
                                     const lynx_internal::KernelTable& kt,
                                     const uint8_t* const*             shards,
                                     const uint32_t*                   erasure_pos,
                                     uint32_t                          erasure_count,
                                     size_t                            subpacket_bytes,
                                     uint8_t* const*                   staged_pool,
                                     uint32_t*                         out_union_pos,
                                     uint32_t*                         out_union_count,
                                     uint32_t*                         out_err_pos,
                                     uint32_t*                         out_err_count,
                                     void*                             ws,
                                     size_t                            ws_bytes) noexcept {
    const size_t req = f2_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    uint8_t err_seen[kMaxNodes];
    memset(err_seen, 0, sizeof(err_seen));
    uint32_t local_err[kMaxParity];

    F2SolveLayout lo{};
    if (!plan_f2_solve_layout(plan, plan.r, subpacket_bytes, ws, req, &lo)) {
        return LYNX_INTERNAL_ERROR;
    }

    const uint32_t p = plan.p;
    if (plan.field_bits == 8u) {
        uint8_t x_k[kMaxNodes];
        uint8_t s_k[kMaxParity];
        for (size_t off = 0u; off < subpacket_bytes; off += lo.chunk) {
            const size_t len = (subpacket_bytes - off < lo.chunk) ? (subpacket_bytes - off) : lo.chunk;
            compute_primitive_syndromes_f2(plan, kt, shards, is_erased, plan.r,
                                           subpacket_bytes, off, len, false, lo);
            const size_t bin_bytes = static_cast<size_t>(plan.r) * len;
            for (uint32_t k_bin = 1u; k_bin < p; ++k_bin) {
                const uint32_t pidx = kF2Tbl.prim255_of_bin[k_bin];
                if (pidx == 0xFFu) continue;
                const uint8_t* bin_ptr = lo.spec_buf + static_cast<size_t>(pidx) * bin_bytes;
                if (is_all_zero(bin_ptr, bin_bytes)) continue;
                const uint8_t wk = gf8_pow(kGf8Gamma, k_bin);
                uint8_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf8_mul(cur_x, wk);
                }
                for (size_t b = 0u; b < len; ++b) {
                    bool nz_b = false;
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint8_t sv = bin_ptr[static_cast<size_t>(row) * len + b];
                        s_k[row] = sv;
                        if (sv != 0u) nz_b = true;
                    }
                    if (!nz_b) continue;
                    uint32_t local_cnt = 0u;
                    if (!grs_bdd_gf8(plan.n, plan.r, x_k, s_k, erasure_pos, erasure_count,
                                     local_err, nullptr, &local_cnt, nullptr)) {
                        return LYNX_UNCORRECTABLE;
                    }
                    for (uint32_t i = 0u; i < local_cnt; ++i) {
                        err_seen[local_err[i]] = 1u;
                    }
                }
            }
        }
    } else {
        uint16_t x_k[kMaxNodes];
        uint16_t s_k[kMaxParity];
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        const size_t total_passes_end = even_bytes + ((subpacket_bytes & 1u) != 0u ? 1u : 0u);
        size_t off = 0u;
        while (off < total_passes_end) {
            const bool is_odd_tail = (off == even_bytes);
            const size_t len = is_odd_tail
                                   ? 2u
                                   : ((even_bytes - off < lo.chunk) ? (even_bytes - off) : lo.chunk);
            const size_t half = len >> 1u;
            const size_t rh   = static_cast<size_t>(plan.r) * half;

            compute_primitive_syndromes_f2(plan, kt, shards, is_erased, plan.r,
                                           subpacket_bytes, off, len, is_odd_tail, lo);

            for (uint32_t k_bin = 1u; k_bin < p; ++k_bin) {
                if (!bit_test(plan.is_prim_bits, k_bin)) continue;
                const uint32_t pidx = (p == 257u)
                    ? (k_bin - 1u)
                    : (((k_bin % 17u) - 1u) * 256u + ((k_bin % 257u) - 1u));
                const uint8_t* bin_lo = lo.spec_buf + static_cast<size_t>(pidx) * (2u * rh);
                const uint8_t* bin_hi = bin_lo + rh;
                if (is_all_zero(bin_lo, 2u * rh)) continue;
                const uint16_t wk = gf16_pow(plan.omega, k_bin);
                uint16_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf16_mul(cur_x, wk);
                }
                for (size_t l = 0u; l < half; ++l) {
                    bool nz_l = false;
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint16_t sv = static_cast<uint16_t>(
                            static_cast<uint16_t>(bin_lo[static_cast<size_t>(row) * half + l]) |
                            (static_cast<uint16_t>(bin_hi[static_cast<size_t>(row) * half + l]) << 8u));
                        s_k[row] = sv;
                        if (sv != 0u) nz_l = true;
                    }
                    if (!nz_l) continue;
                    uint32_t local_cnt = 0u;
                    if (!grs_bdd_gf16(plan.n, plan.r, x_k, s_k, erasure_pos, erasure_count,
                                      local_err, nullptr, &local_cnt, nullptr)) {
                        return LYNX_UNCORRECTABLE;
                    }
                    for (uint32_t i = 0u; i < local_cnt; ++i) {
                        err_seen[local_err[i]] = 1u;
                    }
                }
            }
            off += is_odd_tail ? 1u : len;
        }
    }

    uint32_t err_pos[kMaxParity];
    uint32_t err_count = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (err_seen[j] != 0u) {
            if (err_count >= plan.r) {
                return LYNX_UNCORRECTABLE;
            }
            err_pos[err_count++] = j;
        }
    }
    if (2u * err_count + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    uint32_t union_pos[kMaxParity];
    uint32_t union_count = 0u;
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        union_pos[union_count++] = erasure_pos[i];
    }
    for (uint32_t i = 0u; i < err_count; ++i) {
        union_pos[union_count++] = err_pos[i];
    }

    if (union_count == 0u) {
        if (f2_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes) != LYNX_SUCCESS) {
            return LYNX_UNCORRECTABLE;
        }
        *out_union_count = 0u;
        *out_err_count = 0u;
        return LYNX_SUCCESS;
    }

    const LynxResult dec_r = f2_decode_erasures_staged_simd(
        plan, kt, shards, union_pos, union_count, subpacket_bytes,
        staged_pool, ws, ws_bytes, false);
    if (dec_r != LYNX_SUCCESS) {
        return (dec_r == LYNX_INTEGRITY_FAILURE) ? LYNX_UNCORRECTABLE : dec_r;
    }

    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    uint32_t real_cnt = 0u;
    for (uint32_t i = 0u; i < err_count; ++i) {
        const uint32_t node = err_pos[i];
        if (memcmp(shards[node], staged_pool[erasure_count + i], shard_bytes) != 0) {
            if (out_err_pos != nullptr) {
                out_err_pos[real_cnt] = node;
            }
            ++real_cnt;
        }
    }
    if (2u * real_cnt + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    for (uint32_t i = 0u; i < union_count; ++i) {
        out_union_pos[i] = union_pos[i];
    }
    *out_union_count = union_count;
    *out_err_count = real_cnt;
    return LYNX_SUCCESS;
}

} // namespace detail

// ============================================================================
// Public Exported 5,683-mul DFT-257 Strip SIMD API (declared in cyclic_engine.hpp)
// ============================================================================

size_t dft257_gf16_strip_workspace_bytes(size_t strip_bytes) noexcept {
    if (strip_bytes == 0u || (strip_bytes & 1u) != 0u) {
        return 0u;
    }
    size_t stride = 0u;
    if (!detail::checked_align64_sz(strip_bytes, &stride)) {
        return SIZE_MAX;
    }
    size_t total = 0u;
    if (!detail::checked_mul_sz(detail::kDft257WorkStrips, stride, &total)) {
        return SIZE_MAX;
    }
    return total;
}

LynxResult dft257_gf16_strip_simd(const lynx_internal::KernelTable& kt,
                                  const uint8_t* const*             in_rows,
                                  uint8_t* const*                   out_rows,
                                  size_t                            strip_bytes,
                                  void*                             workspace,
                                  size_t                            workspace_bytes,
                                  uint32_t*                         out_mul_count) noexcept {
    if (in_rows == nullptr || out_rows == nullptr ||
        strip_bytes == 0u || (strip_bytes & 1u) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (kt.xor_acc == nullptr || kt.xor_diff == nullptr || kt.gf16_mul == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const size_t req = dft257_gf16_strip_workspace_bytes(strip_bytes);
    if (req == SIZE_MAX) {
        return LYNX_OVERFLOW;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((reinterpret_cast<uintptr_t>(workspace) % kCyclicEngineAlignment) != 0u) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&kt, sizeof(kt)) ||
        !detail::addr_span_valid(in_rows, static_cast<size_t>(257u) * sizeof(const uint8_t*)) ||
        !detail::addr_span_valid(out_rows, static_cast<size_t>(257u) * sizeof(uint8_t*)) ||
        (out_mul_count != nullptr && !detail::addr_span_valid(out_mul_count, sizeof(uint32_t)))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[3] = {
        {&kt, sizeof(kt)},
        {in_rows, static_cast<size_t>(257u) * sizeof(const uint8_t*)},
        {out_rows, static_cast<size_t>(257u) * sizeof(uint8_t*)},
    };
    const ByteSpan meta_out[2] = {
        {workspace, workspace_bytes},
        {out_mul_count, (out_mul_count != nullptr) ? sizeof(uint32_t) : 0u},
    };
    if (spans_pairwise_overlap(meta_out, 2u) ||
        spans_lists_overlap(meta_out, 2u, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < 257u; ++i) {
        if (in_rows[i] == nullptr || out_rows[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(in_rows[i], strip_bytes) ||
            !detail::addr_span_valid(out_rows[i], strip_bytes)) {
            return LYNX_OVERFLOW;
        }
    }
    for (uint32_t i = 0u; i < 257u; ++i) {
        if (span_overlaps_any(in_rows[i], strip_bytes, meta_out, 2u) ||
            span_overlaps_any(out_rows[i], strip_bytes, meta_out, 2u) ||
            span_overlaps_any(out_rows[i], strip_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = i + 1u; j < 257u; ++j) {
            if (spans_overlap(out_rows[i], strip_bytes, out_rows[j], strip_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t j = 0u; j < 257u; ++j) {
            if (out_rows[i] != in_rows[j] &&
                spans_overlap(out_rows[i], strip_bytes, in_rows[j], strip_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    size_t stride = 0u;
    (void)detail::checked_align64_sz(strip_bytes, &stride);
    uint8_t* ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* A     = ws_u8;
    uint8_t* C     = ws_u8 + 256u * stride;
    uint8_t* in0   = ws_u8 + 512u * stride;
    uint8_t* kara  = ws_u8 + 513u * stride;

    memcpy(in0, in_rows[0], strip_bytes);
    for (uint32_t m = 0u; m < 256u; ++m) {
        memcpy(A + static_cast<size_t>(m) * stride,
               in_rows[detail::kF2Tbl.g257_inv[m]],
               strip_bytes);
    }
    detail::zeta_strip(kt, A, 8u, strip_bytes, stride);
    kt.xor_diff(in0, A, out_rows[0], strip_bytes);

    uint32_t mul_cnt = 0u;
    detail::short_kara_gf16_strip(kt, A, detail::kF2Tbl.w257_zeta, C, 256u,
                                  strip_bytes, stride, kara, &mul_cnt);
    kt.xor_acc(C + 255u * stride, in0, strip_bytes);
    detail::zeta_strip(kt, C, 8u, strip_bytes, stride);
    for (uint32_t k = 0u; k < 256u; ++k) {
        memcpy(out_rows[detail::kF2Tbl.g257_pow[k]],
               C + static_cast<size_t>(k) * stride,
               strip_bytes);
    }
    if (out_mul_count != nullptr) {
        *out_mul_count = mul_cnt;
    }
    return LYNX_SUCCESS;
}

} // namespace cyclic
} // namespace lynx
