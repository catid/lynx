// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_dft.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {

namespace {

constexpr uint8_t gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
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
            aa = static_cast<uint8_t>(aa ^ 0x1Du);
        }
        bb = static_cast<uint8_t>(bb >> 1u);
    }
    return p;
}

constexpr uint8_t gf8_pow_ce(uint8_t a, uint32_t e) noexcept {
    uint8_t res = 1u;
    uint8_t base = a;
    uint32_t exp = e;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            res = gf8_mul_ce(res, base);
        }
        base = gf8_mul_ce(base, base);
        exp >>= 1u;
    }
    return res;
}

struct Omega15Table {
    uint8_t pow[15];
    uint8_t w3;
    uint8_t w5_zeta[4];
};

constexpr Omega15Table make_omega15_table() noexcept {
    Omega15Table t{};
    for (uint32_t i = 0u; i < 15u; ++i) {
        t.pow[i] = gf8_pow_ce(kGf8Omega15, i);
    }
    t.w3 = t.pow[5];
    const uint8_t b0 = t.pow[3];
    const uint8_t b1 = t.pow[6];
    const uint8_t b2 = t.pow[12];
    const uint8_t b3 = t.pow[9];
    t.w5_zeta[0] = static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3);
    t.w5_zeta[1] = static_cast<uint8_t>(b1 ^ b3);
    t.w5_zeta[2] = static_cast<uint8_t>(b2 ^ b3);
    t.w5_zeta[3] = b3;
    return t;
}

constexpr Omega15Table kOm15 = make_omega15_table();

static_assert(kOm15.w5_zeta[0] == 1u, "w5 + w5^2 + w5^4 + w5^3 must equal 1");
static_assert(gf8_pow_ce(kGf8Gamma, 17u) == kGf8Omega15, "omega_15 must equal 0x03^17");
static_assert(gf8_pow_ce(kOm15.w3, 3u) == 1u && kOm15.w3 != 1u, "w3 must have order 3");

constexpr void unpack_coords_ce(uint32_t dims, uint32_t w, uint32_t z[3]) noexcept {
    z[0] = w % kDftM;
    const uint32_t q1 = w / kDftM;
    if (dims == 2u) {
        z[1] = q1;
        z[2] = 0u;
    } else {
        z[1] = q1 % kDftM;
        z[2] = q1 / kDftM;
    }
}

constexpr uint32_t pack_coords(uint32_t dims, const uint32_t z[3]) noexcept {
    if (dims == 2u) {
        return z[0] + kDftM * z[1];
    }
    return z[0] + kDftM * z[1] + (kDftM * kDftM) * z[2];
}

constexpr bool eval_predicate_ce(uint32_t dims, uint32_t w, uint32_t target_grp) noexcept {
    uint32_t z[3] = {0u, 0u, 0u};
    unpack_coords_ce(dims, w, z);
    if (target_grp < dims) {
        return z[target_grp] == 0u;
    }
    const uint32_t sum = (dims == 2u) ? (z[0] + z[1]) : (z[0] + z[1] + z[2]);
    return (sum % kDftM) == 0u;
}

// Inverse Binary Reflected Gray Code rank lookup (sig -> bucket rank).
constexpr uint8_t kGrayRank2[4] = {0u, 1u, 3u, 2u};
constexpr uint8_t kGrayRank3[8] = {0u, 1u, 3u, 2u, 7u, 6u, 4u, 5u};

struct GrayTableG3 {
    uint16_t phys[3][kDftAlphaG3];
    uint16_t logi[3][kDftAlphaG3];
};

struct GrayTableG4 {
    uint16_t phys[4][kDftAlphaG4];
    uint16_t logi[4][kDftAlphaG4];
};

constexpr GrayTableG3 make_gray_g3() noexcept {
    GrayTableG3 tbl{};
    for (uint32_t a = 0u; a < 3u; ++a) {
        uint32_t other[2] = {0u, 0u};
        uint32_t oi = 0u;
        for (uint32_t b = 0u; b < 3u; ++b) {
            if (b != a) {
                other[oi++] = b;
            }
        }
        uint32_t counts[4] = {0u, 0u, 0u, 0u};
        uint8_t ranks[kDftAlphaG3] = {};
        for (uint32_t w = 0u; w < kDftAlphaG3; ++w) {
            uint32_t sig = 0u;
            if (eval_predicate_ce(2u, w, other[0])) {
                sig |= 2u;
            }
            if (eval_predicate_ce(2u, w, other[1])) {
                sig |= 1u;
            }
            const uint8_t rk = kGrayRank2[sig];
            ranks[w] = rk;
            ++counts[rk];
        }
        uint32_t off[4] = {0u, 0u, 0u, 0u};
        for (uint32_t r = 1u; r < 4u; ++r) {
            off[r] = off[r - 1u] + counts[r - 1u];
        }
        for (uint32_t w = 0u; w < kDftAlphaG3; ++w) {
            const uint32_t p = off[ranks[w]]++;
            tbl.phys[a][w] = static_cast<uint16_t>(p);
            tbl.logi[a][p] = static_cast<uint16_t>(w);
        }
    }
    return tbl;
}

constexpr GrayTableG4 make_gray_g4() noexcept {
    GrayTableG4 tbl{};
    for (uint32_t a = 0u; a < 4u; ++a) {
        uint32_t other[3] = {0u, 0u, 0u};
        uint32_t oi = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b != a) {
                other[oi++] = b;
            }
        }
        uint32_t counts[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint8_t ranks[kDftAlphaG4] = {};
        uint32_t w = 0u;
        for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
            for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                for (uint32_t z0 = 0u; z0 < kDftM; ++z0, ++w) {
                    const uint32_t z[3] = {z0, z1, z2};
                    const uint32_t sum_mod = (z0 + z1 + z2) % kDftM;
                    uint32_t sig = 0u;
                    for (uint32_t bi = 0u; bi < 3u; ++bi) {
                        const uint32_t b = other[bi];
                        const bool pred = (b < 3u) ? (z[b] == 0u) : (sum_mod == 0u);
                        if (pred) {
                            sig |= (1u << (2u - bi));
                        }
                    }
                    const uint8_t rk = kGrayRank3[sig];
                    ranks[w] = rk;
                    ++counts[rk];
                }
            }
        }
        uint32_t off[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        for (uint32_t r = 1u; r < 8u; ++r) {
            off[r] = off[r - 1u] + counts[r - 1u];
        }
        for (uint32_t wi = 0u; wi < kDftAlphaG4; ++wi) {
            const uint32_t p = off[ranks[wi]]++;
            tbl.phys[a][wi] = static_cast<uint16_t>(p);
            tbl.logi[a][p] = static_cast<uint16_t>(wi);
        }
    }
    return tbl;
}

// Pure .rodata shared Gray-bucket lookup tables (zero .init_array, zero COMDAT).
constinit const GrayTableG3 kGrayG3 = make_gray_g3();
constinit const GrayTableG4 kGrayG4 = make_gray_g4();

// Pure .rodata O(1) Gray-bucket foreign-helper extent table (<= 2 runs per (helper_g, target_g)!).
struct GrayExtPair {
    uint16_t start[2];
    uint16_t count[2];
    uint8_t  num_ext;
};

struct GrayExtentTable {
    GrayExtPair g3[3][3];
    GrayExtPair g4[4][4];
};

// Closed-form bucket-level builder (< 1,000 constexpr steps — well under Clang's 1M default!):
// Every subset of d <= dims predicates over (Z/15Z)^dims is linearly independent, so a bucket
// with popcount(sig) == p has exact size (15 - 1)^(dims - p) = 14^(dims - p)!
constexpr GrayExtentTable make_gray_extent_table() noexcept {
    GrayExtentTable t{};

    // dims == 2 (G3): sig_of_rk2 is the inverse of kGrayRank2 = {0, 1, 3, 2}.
    constexpr uint8_t kSigOfRk2[4]  = {0u, 1u, 3u, 2u};
    constexpr uint16_t kCntOfRk2[4] = {196u, 14u, 1u, 14u};
    constexpr uint16_t kOffOfRk2[4] = {0u, 196u, 210u, 211u};
    for (uint32_t gj = 0u; gj < 3u; ++gj) {
        uint32_t other[2] = {0u, 0u};
        uint32_t oi = 0u;
        for (uint32_t b = 0u; b < 3u; ++b) {
            if (b != gj) {
                other[oi++] = b;
            }
        }
        for (uint32_t tg = 0u; tg < 3u; ++tg) {
            if (gj == tg) {
                t.g3[gj][tg].start[0] = 0u;
                t.g3[gj][tg].count[0] = static_cast<uint16_t>(kDftAlphaG3);
                t.g3[gj][tg].num_ext  = 1u;
                continue;
            }
            const uint32_t bit_mask = (tg == other[0]) ? 2u : 1u;
            uint8_t n = 0u;
            bool in_run = false;
            uint16_t run_s = 0u;
            uint16_t run_c = 0u;
            for (uint32_t rk = 0u; rk < 4u; ++rk) {
                const bool need = (kSigOfRk2[rk] & bit_mask) != 0u;
                if (need) {
                    if (!in_run) {
                        in_run = true;
                        run_s = kOffOfRk2[rk];
                        run_c = kCntOfRk2[rk];
                    } else {
                        run_c = static_cast<uint16_t>(run_c + kCntOfRk2[rk]);
                    }
                } else if (in_run) {
                    t.g3[gj][tg].start[n] = run_s;
                    t.g3[gj][tg].count[n] = run_c;
                    ++n;
                    in_run = false;
                }
            }
            if (in_run) {
                t.g3[gj][tg].start[n] = run_s;
                t.g3[gj][tg].count[n] = run_c;
                ++n;
            }
            t.g3[gj][tg].num_ext = n;
        }
    }

    // dims == 3 (G4): sig_of_rk3 is the inverse of kGrayRank3 = {0, 1, 3, 2, 7, 6, 4, 5}.
    constexpr uint8_t kSigOfRk3[8]  = {0u, 1u, 3u, 2u, 6u, 7u, 5u, 4u};
    constexpr uint16_t kCntOfRk3[8] = {2744u, 196u, 14u, 196u, 14u, 1u, 14u, 196u};
    constexpr uint16_t kOffOfRk3[8] = {0u, 2744u, 2940u, 2954u, 3150u, 3164u, 3165u, 3179u};
    for (uint32_t gj = 0u; gj < 4u; ++gj) {
        uint32_t other[3] = {0u, 0u, 0u};
        uint32_t oi = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b != gj) {
                other[oi++] = b;
            }
        }
        for (uint32_t tg = 0u; tg < 4u; ++tg) {
            if (gj == tg) {
                t.g4[gj][tg].start[0] = 0u;
                t.g4[gj][tg].count[0] = static_cast<uint16_t>(kDftAlphaG4);
                t.g4[gj][tg].num_ext  = 1u;
                continue;
            }
            const uint32_t bit_mask = (tg == other[0]) ? 4u : ((tg == other[1]) ? 2u : 1u);
            uint8_t n = 0u;
            bool in_run = false;
            uint16_t run_s = 0u;
            uint16_t run_c = 0u;
            for (uint32_t rk = 0u; rk < 8u; ++rk) {
                const bool need = (kSigOfRk3[rk] & bit_mask) != 0u;
                if (need) {
                    if (!in_run) {
                        in_run = true;
                        run_s = kOffOfRk3[rk];
                        run_c = kCntOfRk3[rk];
                    } else {
                        run_c = static_cast<uint16_t>(run_c + kCntOfRk3[rk]);
                    }
                } else if (in_run) {
                    t.g4[gj][tg].start[n] = run_s;
                    t.g4[gj][tg].count[n] = run_c;
                    ++n;
                    in_run = false;
                }
            }
            if (in_run) {
                t.g4[gj][tg].start[n] = run_s;
                t.g4[gj][tg].count[n] = run_c;
                ++n;
            }
            t.g4[gj][tg].num_ext = n;
        }
    }
    return t;
}

constinit const GrayExtentTable kGrayExt = make_gray_extent_table();

inline uint16_t phys_of_log_fast(const DftPlan& plan, uint32_t grp, uint32_t w) noexcept {
    if (plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_LINEAR)) {
        return static_cast<uint16_t>(w);
    }
    return (plan.g == 3u) ? kGrayG3.phys[grp][w] : kGrayG4.phys[grp][w];
}

inline uint16_t log_of_phys_fast(const DftPlan& plan, uint32_t grp, uint32_t phys) noexcept {
    if (plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_LINEAR)) {
        return static_cast<uint16_t>(phys);
    }
    return (plan.g == 3u) ? kGrayG3.logi[grp][phys] : kGrayG4.logi[grp][phys];
}

inline uint32_t shift_logical_w(uint32_t dims,
                                uint32_t w,
                                uint32_t grp,
                                uint32_t shift_mod15) noexcept {
    if (grp >= dims || shift_mod15 == 0u) {
        return w;
    }
    uint32_t z[3];
    unpack_coords_ce(dims, w, z);
    z[grp] = (z[grp] + shift_mod15) % kDftM;
    return pack_coords(dims, z);
}

inline void dft3_1mul(uint8_t x0, uint8_t x1, uint8_t x2,
                      uint8_t* y0, uint8_t* y1, uint8_t* y2) noexcept {
    const uint8_t s = static_cast<uint8_t>(x1 ^ x2);
    *y0 = static_cast<uint8_t>(x0 ^ s);
    const uint8_t t1 = static_cast<uint8_t>(x0 ^ x2 ^ gf8_mul(kOm15.w3, s));
    *y1 = t1;
    *y2 = static_cast<uint8_t>(t1 ^ s);
}

inline void dft5_5mul(const uint8_t x[5], uint8_t y[5]) noexcept {
    // Rader permutation a = [x[1], x[3], x[4], x[2]], involutory 2-bit Zeta.
    // Reusing a02 = a0 ^ a2 and A1 = a1 ^ a3 yields exact 5 muls / 79-XOR PFA-15.
    const uint8_t a0 = x[1];
    const uint8_t a1 = x[3];
    const uint8_t a2 = x[4];
    const uint8_t a3 = x[2];

    const uint8_t a02 = static_cast<uint8_t>(a0 ^ a2);
    const uint8_t A1  = static_cast<uint8_t>(a1 ^ a3);
    const uint8_t A0  = static_cast<uint8_t>(a02 ^ A1);
    const uint8_t A2  = static_cast<uint8_t>(a2 ^ a3);
    const uint8_t A3  = a3;

    const uint8_t W1 = kOm15.w5_zeta[1];
    const uint8_t W2 = kOm15.w5_zeta[2];
    const uint8_t W3 = kOm15.w5_zeta[3];

    const uint8_t p0 = gf8_mul(A0, W1);
    const uint8_t p1 = gf8_mul(A1, W2);
    const uint8_t p2 = gf8_mul(static_cast<uint8_t>(A0 ^ A1),
                               static_cast<uint8_t>(W1 ^ W2));
    const uint8_t p3 = gf8_mul(A0, W3);
    const uint8_t p4 = gf8_mul(A2, W1);

    const uint8_t C0 = A0;
    const uint8_t C1 = static_cast<uint8_t>(A1 ^ p0);
    const uint8_t C2 = static_cast<uint8_t>(A2 ^ p2 ^ p0 ^ p1);
    const uint8_t C3 = static_cast<uint8_t>(A3 ^ p3 ^ p1 ^ p4 ^ x[0]);

    // Inverse 2-bit Superset-Zeta reusing c02 = C0 ^ C2 and z1 = C1 ^ C3.
    const uint8_t c02 = static_cast<uint8_t>(C0 ^ C2);
    const uint8_t z1  = static_cast<uint8_t>(C1 ^ C3);
    const uint8_t z0  = static_cast<uint8_t>(c02 ^ z1);
    const uint8_t z2  = static_cast<uint8_t>(C2 ^ C3);
    const uint8_t z3  = C3;

    y[0] = static_cast<uint8_t>(x[0] ^ A0);
    y[1] = z0;
    y[2] = z1;
    y[3] = z3;
    y[4] = z2;
}

inline uint8_t freq_eval_point(const DftPlan& plan,
                               uint32_t node,
                               const uint32_t k_coords[3]) noexcept {
    const uint32_t grp = plan.node_group[node];
    if (grp >= plan.dims) {
        return plan.beta[node];
    }
    const uint32_t neg_k = (kDftM - k_coords[grp]) % kDftM;
    return gf8_mul(plan.beta[node], kOm15.pow[neg_k]);
}

bool verify_lane_direct(const DftPlan& plan,
                        uint8_t* const* shards,
                        size_t subpacket_bytes,
                        size_t lane_b,
                        const uint32_t* override_pos,
                        uint32_t override_count,
                        const uint8_t* rec_spatial) noexcept {
    int32_t override_idx[kMaxNodes];
    for (uint32_t i = 0u; i < plan.n; ++i) {
        override_idx[i] = -1;
    }
    for (uint32_t i = 0u; i < override_count; ++i) {
        override_idx[override_pos[i]] = static_cast<int32_t>(i);
    }

    uint8_t beta_pow[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        beta_pow[j] = 1u;
    }

    for (uint32_t row = 0u; row < plan.r; ++row) {
        const uint32_t shift_r = row % kDftM;
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            uint8_t acc = 0u;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                const uint32_t gj = plan.node_group[j];
                const uint32_t ws = shift_logical_w(plan.dims, w, gj, shift_r);
                uint8_t sym = 0u;
                if (override_idx[j] >= 0) {
                    sym = rec_spatial[static_cast<size_t>(override_idx[j]) * plan.alpha + ws];
                } else {
                    const uint32_t phys = phys_of_log_fast(plan, gj, ws);
                    sym = shards[j][static_cast<size_t>(phys) * subpacket_bytes + lane_b];
                }
                if (sym != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul(beta_pow[j], sym));
                }
            }
            if (acc != 0u) {
                return false;
            }
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            beta_pow[j] = gf8_mul(beta_pow[j], plan.beta[j]);
        }
    }
    return true;
}

void solve_erasure_lane(const DftPlan& plan,
                        uint8_t* const* shards,
                        const uint32_t* erasure_pos,
                        uint32_t erasure_count,
                        size_t subpacket_bytes,
                        size_t lane_b,
                        const uint8_t* inv_tables,
                        uint8_t* synd_spatial,
                        uint8_t* synd_spec,
                        uint8_t* rec_spec,
                        uint8_t* rec_spatial) noexcept {
    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    uint8_t beta_pow[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        beta_pow[j] = 1u;
    }

    for (uint32_t row = 0u; row < erasure_count; ++row) {
        const uint32_t shift_r = row % kDftM;
        uint8_t* s_row = synd_spatial + static_cast<size_t>(row) * plan.alpha;
        memset(s_row, 0, plan.alpha);
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) {
                continue;
            }
            const uint32_t gj = plan.node_group[j];
            const uint8_t coef = beta_pow[j];
            const uint8_t* shard_j = shards[j];
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                const uint32_t ws = shift_logical_w(plan.dims, w, gj, shift_r);
                const uint32_t phys = phys_of_log_fast(plan, gj, ws);
                const uint8_t sym = shard_j[static_cast<size_t>(phys) * subpacket_bytes + lane_b];
                if (sym != 0u) {
                    s_row[w] = static_cast<uint8_t>(s_row[w] ^ gf8_mul(coef, sym));
                }
            }
        }
        dft_nd_fwd(plan.dims, s_row, synd_spec + static_cast<size_t>(row) * plan.alpha);
        for (uint32_t j = 0u; j < plan.n; ++j) {
            beta_pow[j] = gf8_mul(beta_pow[j], plan.beta[j]);
        }
    }

    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;
    for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
        const uint8_t* inv_k = inv_tables + static_cast<size_t>(k_idx) * mat_stride;
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint8_t* inv_row = inv_k + static_cast<size_t>(i) * erasure_count;
            uint8_t acc = 0u;
            for (uint32_t row = 0u; row < erasure_count; ++row) {
                const uint8_t sv = synd_spec[static_cast<size_t>(row) * plan.alpha + k_idx];
                if (sv != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul(inv_row[row], sv));
                }
            }
            rec_spec[static_cast<size_t>(i) * plan.alpha + k_idx] = acc;
        }
    }

    for (uint32_t i = 0u; i < erasure_count; ++i) {
        dft_nd_inv(plan.dims,
                   rec_spec + static_cast<size_t>(i) * plan.alpha,
                   rec_spatial + static_cast<size_t>(i) * plan.alpha);
    }
}

bool build_erasure_inverses(const DftPlan& plan,
                            const uint32_t* erasure_pos,
                            uint32_t erasure_count,
                            uint8_t* inv_tables) noexcept {
    uint8_t mat[kDftMaxGroupSize * kDftMaxGroupSize];
    uint8_t work[kDftMaxGroupSize * kDftMaxGroupSize];
    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;

    for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
        uint32_t k_coords[3];
        unpack_coords_ce(plan.dims, k_idx, k_coords);

        uint8_t x_e[kDftMaxGroupSize];
        for (uint32_t c = 0u; c < erasure_count; ++c) {
            x_e[c] = freq_eval_point(plan, erasure_pos[c], k_coords);
            mat[c] = 1u;
        }
        for (uint32_t row = 1u; row < erasure_count; ++row) {
            for (uint32_t c = 0u; c < erasure_count; ++c) {
                mat[static_cast<size_t>(row) * erasure_count + c] =
                    gf8_mul(mat[static_cast<size_t>(row - 1u) * erasure_count + c], x_e[c]);
            }
        }
        if (!gf8_mat_inv(mat, inv_tables + static_cast<size_t>(k_idx) * mat_stride,
                         erasure_count, work)) {
            return false;
        }
    }
    return true;
}

} // namespace

LynxResult dft_validate_config(LynxProfile profile,
                               uint32_t k,
                               uint32_t r,
                               uint32_t l,
                               LynxLayout layout,
                               uint64_t shard_bytes) noexcept {
    uint32_t g = 0u;
    uint32_t alpha = 0u;
    if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3)) {
        g = 3u;
        alpha = kDftAlphaG3;
    } else if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G4)) {
        g = 4u;
        alpha = kDftAlphaG4;
    } else {
        return LYNX_UNSUPPORTED;
    }

    if (l != 0u || k == 0u || r < kDftM) {
        return LYNX_INVALID_GEOMETRY;
    }
    const uint64_t n64 = static_cast<uint64_t>(k) + static_cast<uint64_t>(r);
    if (n64 > 255u) {
        return LYNX_INVALID_GEOMETRY;
    }
    const uint32_t n = static_cast<uint32_t>(n64);
    const uint32_t min_group = n / g;
    const uint32_t max_group = (n + g - 1u) / g;
    if (min_group < r || max_group > kDftMaxGroupSize) {
        return LYNX_INVALID_GEOMETRY;
    }

    if (layout != static_cast<LynxLayout>(LYNX_LAYOUT_AUTO) &&
        layout != static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR) &&
        layout != static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET)) {
        return LYNX_UNSUPPORTED;
    }

    if (shard_bytes != 0u) {
        const uint64_t grid = 64u * static_cast<uint64_t>(alpha);
        if (shard_bytes < grid || (shard_bytes % grid) != 0u) {
            return LYNX_INVALID_SIZE;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult dft_plan_init(DftPlan* plan,
                         LynxProfile profile,
                         uint32_t k,
                         uint32_t r,
                         LynxLayout layout) noexcept {
    if (plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult vr = dft_validate_config(profile, k, r, 0u, layout, 0u);
    if (vr != LYNX_SUCCESS) {
        return vr;
    }

    const uint32_t resolved_layout =
        (layout == static_cast<LynxLayout>(LYNX_LAYOUT_AUTO))
            ? static_cast<uint32_t>(LYNX_LAYOUT_GRAY_BUCKET)
            : static_cast<uint32_t>(layout);

    memset(plan, 0, sizeof(*plan));
    plan->profile = profile;
    plan->layout = resolved_layout;
    plan->g = (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3)) ? 3u : 4u;
    plan->dims = plan->g - 1u;
    plan->alpha = (plan->g == 3u) ? kDftAlphaG3 : kDftAlphaG4;
    plan->k = k;
    plan->r = r;
    plan->n = k + r;
    plan->has_witness = (r >= 16u);

    const uint32_t base = plan->n / plan->g;
    const uint32_t rem = plan->n % plan->g;
    uint32_t cursor = 0u;
    for (uint32_t a = 0u; a < plan->g; ++a) {
        const uint32_t sz = base + ((a < rem) ? 1u : 0u);
        plan->group_start[a] = cursor;
        plan->group_size[a] = sz;
        for (uint32_t u = 0u; u < sz; ++u) {
            const uint32_t node = cursor + u;
            plan->node_group[node] = static_cast<uint8_t>(a);
            plan->node_local[node] = static_cast<uint8_t>(u);
            const uint32_t c = 2u * a + (u / kDftM);
            const uint32_t t = u % kDftM;
            const uint8_t b = gf8_mul(gf8_pow(kGf8Gamma, c), kOm15.pow[t]);
            plan->beta[node] = b;
            plan->beta_pow15[node] = gf8_pow(b, 15u);
        }
        cursor += sz;
    }

    uint8_t vp[kDftMaxGroupSize * kDftMaxGroupSize];
    uint8_t work[kDftMaxGroupSize * kDftMaxGroupSize];
    for (uint32_t p = 0u; p < r; ++p) {
        const uint8_t bp = plan->beta[k + p];
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < r; ++row) {
            vp[static_cast<size_t>(row) * r + p] = cur;
            cur = gf8_mul(cur, bp);
        }
    }
    if (!gf8_mat_inv(vp, plan->vp_inv, r, work)) {
        return LYNX_INTERNAL_ERROR;
    }
    return LYNX_SUCCESS;
}

uint16_t dft_phys_of_logical(const DftPlan& plan, uint32_t group, uint32_t logical_w) noexcept {
    if (group >= plan.g || logical_w >= plan.alpha) {
        return 0u;
    }
    return phys_of_log_fast(plan, group, logical_w);
}

uint16_t dft_logical_of_phys(const DftPlan& plan, uint32_t group, uint32_t phys_p) noexcept {
    if (group >= plan.g || phys_p >= plan.alpha) {
        return 0u;
    }
    return log_of_phys_fast(plan, group, phys_p);
}

uint32_t dft_gray_foreign_runs(uint32_t dims,
                               uint32_t helper_grp,
                               uint32_t target_grp,
                               uint32_t start_out[2],
                               uint32_t count_out[2]) noexcept {
    if (dims != 2u && dims != 3u) {
        return 0u;
    }
    const uint32_t max_g = (dims == 2u) ? 3u : 4u;
    if (helper_grp >= max_g || target_grp >= max_g) {
        return 0u;
    }
    const GrayExtPair& ep = (dims == 2u) ? kGrayExt.g3[helper_grp][target_grp]
                                         : kGrayExt.g4[helper_grp][target_grp];
    for (uint32_t i = 0u; i < ep.num_ext; ++i) {
        start_out[i] = ep.start[i];
        count_out[i] = ep.count[i];
    }
    return ep.num_ext;
}

size_t dft_scratch_bytes(const DftPlan& plan) noexcept {
    const size_t inv_bytes = static_cast<size_t>(plan.alpha) *
                             static_cast<size_t>(plan.r) *
                             static_cast<size_t>(plan.r);
    const size_t lane_buf = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha);
    return inv_bytes + 4u * lane_buf;
}

size_t dft_single_repair_max_extents(const DftPlan& plan) noexcept {
    if (plan.n <= 1u) {
        return 0u;
    }
    if (plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_GRAY_BUCKET)) {
        const size_t max_per_helper = (plan.g == 3u) ? 1u : 2u;
        return static_cast<size_t>(plan.n - 1u) * max_per_helper;
    }
    return static_cast<size_t>(plan.n - 1u) * static_cast<size_t>(plan.alpha / kDftM);
}

void dft_pfa15_fwd(const uint8_t in[15], uint8_t out[15]) noexcept {
    uint8_t grid[3][5];
    for (uint32_t n1 = 0u; n1 < 3u; ++n1) {
        for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
            grid[n1][n2] = in[(5u * n1 + 3u * n2) % 15u];
        }
    }
    for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
        uint8_t y0 = 0u;
        uint8_t y1 = 0u;
        uint8_t y2 = 0u;
        dft3_1mul(grid[0][n2], grid[1][n2], grid[2][n2], &y0, &y1, &y2);
        grid[0][n2] = y0;
        grid[1][n2] = y1;
        grid[2][n2] = y2;
    }
    for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
        uint8_t row_out[5];
        dft5_5mul(grid[k1], row_out);
        for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
            out[(10u * k1 + 6u * k2) % 15u] = row_out[k2];
        }
    }
}

void dft_pfa15_inv(const uint8_t in[15], uint8_t out[15]) noexcept {
    uint8_t tmp[15];
    dft_pfa15_fwd(in, tmp);
    out[0] = tmp[0];
    for (uint32_t i = 1u; i < 15u; ++i) {
        out[i] = tmp[15u - i];
    }
}

void dft_nd_fwd(uint32_t dims, const uint8_t* in, uint8_t* out) noexcept {
    if ((dims != 2u && dims != 3u) || in == nullptr || out == nullptr) {
        return;
    }
    const uint32_t alpha = (dims == 2u) ? kDftAlphaG3 : kDftAlphaG4;
    if (in != out) {
        memmove(out, in, alpha);
    }
    for (uint32_t base = 0u; base < alpha; base += kDftM) {
        uint8_t v_in[15];
        uint8_t v_out[15];
        memcpy(v_in, out + base, 15u);
        dft_pfa15_fwd(v_in, v_out);
        memcpy(out + base, v_out, 15u);
    }
    const uint32_t z2_lim = (dims == 2u) ? 1u : kDftM;
    for (uint32_t z2 = 0u; z2 < z2_lim; ++z2) {
        const uint32_t plane = z2 * (kDftM * kDftM);
        for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
            uint8_t v_in[15];
            uint8_t v_out[15];
            for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                v_in[z1] = out[plane + z1 * kDftM + z0];
            }
            dft_pfa15_fwd(v_in, v_out);
            for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                out[plane + z1 * kDftM + z0] = v_out[z1];
            }
        }
    }
    if (dims == 3u) {
        for (uint32_t xy = 0u; xy < kDftAlphaG3; ++xy) {
            uint8_t v_in[15];
            uint8_t v_out[15];
            for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
                v_in[z2] = out[z2 * kDftAlphaG3 + xy];
            }
            dft_pfa15_fwd(v_in, v_out);
            for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
                out[z2 * kDftAlphaG3 + xy] = v_out[z2];
            }
        }
    }
}

void dft_nd_inv(uint32_t dims, const uint8_t* in, uint8_t* out) noexcept {
    if ((dims != 2u && dims != 3u) || in == nullptr || out == nullptr) {
        return;
    }
    const uint32_t alpha = (dims == 2u) ? kDftAlphaG3 : kDftAlphaG4;
    if (in != out) {
        memmove(out, in, alpha);
    }
    for (uint32_t base = 0u; base < alpha; base += kDftM) {
        uint8_t v_in[15];
        uint8_t v_out[15];
        memcpy(v_in, out + base, 15u);
        dft_pfa15_inv(v_in, v_out);
        memcpy(out + base, v_out, 15u);
    }
    const uint32_t z2_lim = (dims == 2u) ? 1u : kDftM;
    for (uint32_t z2 = 0u; z2 < z2_lim; ++z2) {
        const uint32_t plane = z2 * (kDftM * kDftM);
        for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
            uint8_t v_in[15];
            uint8_t v_out[15];
            for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                v_in[z1] = out[plane + z1 * kDftM + z0];
            }
            dft_pfa15_inv(v_in, v_out);
            for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                out[plane + z1 * kDftM + z0] = v_out[z1];
            }
        }
    }
    if (dims == 3u) {
        for (uint32_t xy = 0u; xy < kDftAlphaG3; ++xy) {
            uint8_t v_in[15];
            uint8_t v_out[15];
            for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
                v_in[z2] = out[z2 * kDftAlphaG3 + xy];
            }
            dft_pfa15_inv(v_in, v_out);
            for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
                out[z2 * kDftAlphaG3 + xy] = v_out[z2];
            }
        }
    }
}

LynxResult dft_encode(const DftPlan& plan,
                      const uint8_t* const* data_shards,
                      uint8_t* const* parity_shards,
                      size_t subpacket_bytes) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (data_shards == nullptr || parity_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t j = 0u; j < plan.k; ++j) {
        if (data_shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    for (uint32_t p = 0u; p < plan.r; ++p) {
        if (parity_shards[p] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    // Reject output aliasing with plan, pointer tables, any data input, or any other parity output.
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {data_shards, static_cast<size_t>(plan.k) * sizeof(const uint8_t*)},
        {parity_shards, static_cast<size_t>(plan.r) * sizeof(uint8_t*)},
    };
    for (uint32_t p = 0u; p < plan.r; ++p) {
        if (span_overlaps_any(parity_shards[p], shard_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < plan.k; ++j) {
            if (spans_overlap(parity_shards[p], shard_bytes, data_shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t p2 = p + 1u; p2 < plan.r; ++p2) {
            if (spans_overlap(parity_shards[p], shard_bytes, parity_shards[p2], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t bpow[kMaxNodes][kDftMaxGroupSize];
    for (uint32_t j = 0u; j < plan.k; ++j) {
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < plan.r; ++row) {
            bpow[j][row] = cur;
            cur = gf8_mul(cur, plan.beta[j]);
        }
    }

    static constexpr size_t kChunk = 64u;
    uint8_t s_data[kDftMaxGroupSize][kChunk];

    for (uint32_t w = 0u; w < plan.alpha; ++w) {
        const uint32_t p_dst = phys_of_log_fast(plan, plan.dims, w);
        for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
            const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
            for (uint32_t row = 0u; row < plan.r; ++row) {
                memset(s_data[row], 0, len);
            }
            for (uint32_t j = 0u; j < plan.k; ++j) {
                const uint32_t gj = plan.node_group[j];
                const uint8_t* d_ptr = data_shards[j];
                if (gj == plan.dims) {
                    const uint32_t p_src = phys_of_log_fast(plan, gj, w);
                    const uint8_t* src = d_ptr + static_cast<size_t>(p_src) * subpacket_bytes + off;
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint8_t coef = bpow[j][row];
                        uint8_t* dst = s_data[row];
                        for (size_t i = 0u; i < len; ++i) {
                            dst[i] = static_cast<uint8_t>(dst[i] ^ gf8_mul(coef, src[i]));
                        }
                    }
                } else {
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint32_t ws = shift_logical_w(plan.dims, w, gj, row % kDftM);
                        const uint32_t p_src = phys_of_log_fast(plan, gj, ws);
                        const uint8_t* src = d_ptr + static_cast<size_t>(p_src) * subpacket_bytes + off;
                        const uint8_t coef = bpow[j][row];
                        uint8_t* dst = s_data[row];
                        for (size_t i = 0u; i < len; ++i) {
                            dst[i] = static_cast<uint8_t>(dst[i] ^ gf8_mul(coef, src[i]));
                        }
                    }
                }
            }
            for (uint32_t p = 0u; p < plan.r; ++p) {
                uint8_t* out = parity_shards[p] + static_cast<size_t>(p_dst) * subpacket_bytes + off;
                memset(out, 0, len);
                const uint8_t* vp_row = plan.vp_inv + static_cast<size_t>(p) * plan.r;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint8_t coef = vp_row[row];
                    if (coef == 0u) {
                        continue;
                    }
                    const uint8_t* src = s_data[row];
                    for (size_t i = 0u; i < len; ++i) {
                        out[i] = static_cast<uint8_t>(out[i] ^ gf8_mul(coef, src[i]));
                    }
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult dft_verify(const DftPlan& plan,
                      const uint8_t* const* shards,
                      size_t subpacket_bytes) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    uint8_t beta_pow[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        beta_pow[j] = 1u;
    }

    static constexpr size_t kChunk = 64u;
    uint8_t acc[kChunk];

    for (uint32_t row = 0u; row < plan.r; ++row) {
        const uint32_t shift_r = row % kDftM;
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
                const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
                memset(acc, 0, len);
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    const uint32_t gj = plan.node_group[j];
                    const uint32_t ws = shift_logical_w(plan.dims, w, gj, shift_r);
                    const uint32_t phys = phys_of_log_fast(plan, gj, ws);
                    const uint8_t* src = shards[j] + static_cast<size_t>(phys) * subpacket_bytes + off;
                    const uint8_t coef = beta_pow[j];
                    for (size_t i = 0u; i < len; ++i) {
                        acc[i] = static_cast<uint8_t>(acc[i] ^ gf8_mul(coef, src[i]));
                    }
                }
                for (size_t i = 0u; i < len; ++i) {
                    if (acc[i] != 0u) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            beta_pow[j] = gf8_mul(beta_pow[j], plan.beta[j]);
        }
    }
    return LYNX_SUCCESS;
}

LynxResult dft_plan_single_repair(const DftPlan& plan,
                                  uint32_t target,
                                  DftHelperReadPlan* helper_plans,
                                  DftExtent* extents_buf,
                                  size_t extents_cap,
                                  uint32_t* out_helper_count,
                                  size_t* out_extent_count,
                                  uint64_t* out_total_subpackets,
                                  uint32_t* out_max_extents_per_helper) noexcept {
    if (target >= plan.n || helper_plans == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const uint32_t a_star = plan.node_group[target];

    // Pass 1: Count exact total extents needed BEFORE touching any output buffer.
    // Under GRAY_BUCKET, lookup per-(gj, a_star) extent counts in O(1) from kGrayExt!
    // Under LINEAR, foreign extents are independent of gj so compute once in O(alpha) instead of O(n * alpha)!
    const bool is_gray = (plan.layout != static_cast<uint32_t>(LYNX_LAYOUT_LINEAR));
    uint32_t linear_foreign_ext_cnt = 0u;
    if (!is_gray) {
        bool in_run = false;
        for (uint32_t phys = 0u; phys < plan.alpha; ++phys) {
            const bool need = eval_predicate_ce(plan.dims, phys, a_star);
            if (need && !in_run) {
                in_run = true;
                ++linear_foreign_ext_cnt;
            } else if (!need && in_run) {
                in_run = false;
            }
        }
    }
    size_t needed_extents = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        const uint32_t gj = plan.node_group[j];
        if (gj == a_star) {
            needed_extents += 1u;
        } else if (is_gray) {
            const GrayExtPair& ep = (plan.g == 3u) ? kGrayExt.g3[gj][a_star]
                                                   : kGrayExt.g4[gj][a_star];
            needed_extents += ep.num_ext;
        } else {
            needed_extents += linear_foreign_ext_cnt;
        }
    }
    if (needed_extents > 0u && extents_buf == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (needed_extents > extents_cap) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    const ByteSpan out_spans[6] = {
        {helper_plans, static_cast<size_t>(plan.n - 1u) * sizeof(DftHelperReadPlan)},
        {extents_buf, needed_extents * sizeof(DftExtent)},
        {out_helper_count, (out_helper_count != nullptr) ? sizeof(uint32_t) : 0u},
        {out_extent_count, (out_extent_count != nullptr) ? sizeof(size_t) : 0u},
        {out_total_subpackets, (out_total_subpackets != nullptr) ? sizeof(uint64_t) : 0u},
        {out_max_extents_per_helper, (out_max_extents_per_helper != nullptr) ? sizeof(uint32_t) : 0u},
    };
    if (spans_pairwise_overlap(out_spans, 6u) ||
        span_overlaps_any(&plan, sizeof(plan), out_spans, 6u)) {
        return LYNX_OVERLAP;
    }

    // Pass 2: Populate all helpers and all extents completely without truncation.
    uint32_t h_idx = 0u;
    size_t ext_cursor = 0u;
    uint64_t total_subpkts = 0u;
    uint32_t max_extents = 0u;
    const uint32_t foreign_sub_cnt = plan.alpha / kDftM;
    bool linear_first_done = false;
    size_t linear_first_off = 0u;

    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        DftHelperReadPlan& hp = helper_plans[h_idx++];
        hp.node = j;
        hp.extent_offset = static_cast<uint32_t>(ext_cursor);
        const uint32_t gj = plan.node_group[j];

        if (gj == a_star) {
            hp.subpacket_count = plan.alpha;
            hp.extent_count = 1u;
            extents_buf[ext_cursor].start_phys = 0u;
            extents_buf[ext_cursor].count = static_cast<uint16_t>(plan.alpha);
            ++ext_cursor;
        } else if (is_gray) {
            const GrayExtPair& ep = (plan.g == 3u) ? kGrayExt.g3[gj][a_star]
                                                   : kGrayExt.g4[gj][a_star];
            hp.subpacket_count = foreign_sub_cnt;
            hp.extent_count = ep.num_ext;
            for (uint32_t e = 0u; e < ep.num_ext; ++e) {
                extents_buf[ext_cursor].start_phys = ep.start[e];
                extents_buf[ext_cursor].count = ep.count[e];
                ++ext_cursor;
            }
        } else if (linear_first_done) {
            memcpy(extents_buf + ext_cursor,
                   extents_buf + linear_first_off,
                   static_cast<size_t>(linear_foreign_ext_cnt) * sizeof(DftExtent));
            ext_cursor += linear_foreign_ext_cnt;
            hp.subpacket_count = foreign_sub_cnt;
            hp.extent_count = linear_foreign_ext_cnt;
        } else {
            linear_first_off = ext_cursor;
            uint32_t ext_cnt = 0u;
            uint32_t sub_cnt = 0u;
            bool in_run = false;
            uint32_t run_start = 0u;
            for (uint32_t phys = 0u; phys < plan.alpha; ++phys) {
                const bool need = eval_predicate_ce(plan.dims, phys, a_star);
                if (need) {
                    ++sub_cnt;
                    if (!in_run) {
                        in_run = true;
                        run_start = phys;
                    }
                } else if (in_run) {
                    extents_buf[ext_cursor].start_phys = static_cast<uint16_t>(run_start);
                    extents_buf[ext_cursor].count = static_cast<uint16_t>(phys - run_start);
                    ++ext_cursor;
                    ++ext_cnt;
                    in_run = false;
                }
            }
            if (in_run) {
                extents_buf[ext_cursor].start_phys = static_cast<uint16_t>(run_start);
                extents_buf[ext_cursor].count = static_cast<uint16_t>(plan.alpha - run_start);
                ++ext_cursor;
                ++ext_cnt;
            }
            hp.subpacket_count = sub_cnt;
            hp.extent_count = ext_cnt;
            linear_first_done = true;
        }
        total_subpkts += hp.subpacket_count;
        if (hp.extent_count > max_extents) {
            max_extents = hp.extent_count;
        }
    }

    if (out_helper_count != nullptr) {
        *out_helper_count = h_idx;
    }
    if (out_extent_count != nullptr) {
        *out_extent_count = ext_cursor;
    }
    if (out_total_subpackets != nullptr) {
        *out_total_subpackets = total_subpkts;
    }
    if (out_max_extents_per_helper != nullptr) {
        *out_max_extents_per_helper = max_extents;
    }
    return LYNX_SUCCESS;
}

LynxResult dft_repair_single_subpackets(const DftPlan& plan,
                                        uint32_t target,
                                        const uint8_t* const* const* helper_subpkts,
                                        uint8_t* target_out,
                                        size_t subpacket_bytes,
                                        bool verify_row15_witness,
                                        uint64_t* out_subpackets_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target >= plan.n || helper_subpkts == nullptr || target_out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (verify_row15_witness && !plan.has_witness) {
        return LYNX_UNSUPPORTED;
    }

    const uint32_t a_star = plan.node_group[target];

    // Pre-validate every required helper pointer and check all input/output overlaps BEFORE mutating.
    const ByteSpan out_spans[2] = {
        {target_out, shard_bytes},
        {out_subpackets_read, (out_subpackets_read != nullptr) ? sizeof(uint64_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {helper_subpkts, static_cast<size_t>(plan.n) * sizeof(const uint8_t* const*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }
    const size_t sub_tbl_bytes = static_cast<size_t>(plan.alpha) * sizeof(const uint8_t*);
    uint64_t total_read = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (helper_subpkts[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(helper_subpkts[j], sub_tbl_bytes, out_spans, 2u)) {
            return LYNX_OVERLAP;
        }
        const uint32_t gj = plan.node_group[j];
        if (gj == a_star) {
            for (uint32_t phys = 0u; phys < plan.alpha; ++phys) {
                if (helper_subpkts[j][phys] == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
                if (span_overlaps_any(helper_subpkts[j][phys], subpacket_bytes, out_spans, 2u)) {
                    return LYNX_OVERLAP;
                }
            }
            total_read += plan.alpha;
        } else {
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                if (!eval_predicate_ce(plan.dims, w, a_star)) {
                    continue;
                }
                const uint32_t phys = phys_of_log_fast(plan, gj, w);
                if (helper_subpkts[j][phys] == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
                if (span_overlaps_any(helper_subpkts[j][phys], subpacket_bytes, out_spans, 2u)) {
                    return LYNX_OVERLAP;
                }
                ++total_read;
            }
        }
    }

    static constexpr size_t kChunk = 64u;
    if (verify_row15_witness) {
        const uint8_t bf15 = plan.beta_pow15[target];
        uint8_t witness_acc[kChunk];
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            if (!eval_predicate_ce(plan.dims, w, a_star)) {
                continue;
            }
            for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
                const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
                memset(witness_acc, 0, len);
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    if (j == target) {
                        continue;
                    }
                    const uint8_t coef = static_cast<uint8_t>(plan.beta_pow15[j] ^ bf15);
                    if (coef == 0u) {
                        continue;
                    }
                    const uint32_t gj = plan.node_group[j];
                    const uint32_t phys = phys_of_log_fast(plan, gj, w);
                    const uint8_t* src = helper_subpkts[j][phys] + off;
                    for (size_t i = 0u; i < len; ++i) {
                        witness_acc[i] = static_cast<uint8_t>(witness_acc[i] ^ gf8_mul(coef, src[i]));
                    }
                }
                for (size_t i = 0u; i < len; ++i) {
                    if (witness_acc[i] != 0u) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
    }

    uint8_t coef_tbl[kDftM][kMaxNodes];
    const uint8_t inv_bf = gf8_inv(plan.beta[target]);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        const uint8_t ratio = gf8_mul(plan.beta[j], inv_bf);
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < kDftM; ++row) {
            coef_tbl[row][j] = cur;
            cur = gf8_mul(cur, ratio);
        }
    }

    for (uint32_t w_t = 0u; w_t < plan.alpha; ++w_t) {
        uint32_t z_t[3];
        unpack_coords_ce(plan.dims, w_t, z_t);

        uint32_t row = 0u;
        uint32_t z_eq[3] = {z_t[0], z_t[1], z_t[2]};
        if (a_star < plan.dims) {
            row = z_t[a_star];
            z_eq[a_star] = 0u;
        } else {
            const uint32_t s = (plan.dims == 2u) ? (z_t[0] + z_t[1]) : (z_t[0] + z_t[1] + z_t[2]);
            row = (kDftM - (s % kDftM)) % kDftM;
        }
        const uint32_t w_eq = pack_coords(plan.dims, z_eq);
        const uint32_t p_dst = phys_of_log_fast(plan, a_star, w_t);
        uint8_t* dst_base = target_out + static_cast<size_t>(p_dst) * subpacket_bytes;
        memset(dst_base, 0, subpacket_bytes);

        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            const uint32_t gj = plan.node_group[j];
            const uint32_t ws = shift_logical_w(plan.dims, w_eq, gj, row);
            const uint32_t phys = phys_of_log_fast(plan, gj, ws);
            const uint8_t* src = helper_subpkts[j][phys];
            const uint8_t c = coef_tbl[row][j];
            if (c == 1u) {
                for (size_t i = 0u; i < subpacket_bytes; ++i) {
                    dst_base[i] = static_cast<uint8_t>(dst_base[i] ^ src[i]);
                }
            } else {
                for (size_t i = 0u; i < subpacket_bytes; ++i) {
                    dst_base[i] = static_cast<uint8_t>(dst_base[i] ^ gf8_mul(c, src[i]));
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult dft_repair_single(const DftPlan& plan,
                             uint32_t target,
                             const uint8_t* const* shards,
                             uint8_t* target_out,
                             size_t subpacket_bytes,
                             bool verify_row15_witness,
                             uint64_t* out_subpackets_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target >= plan.n || shards == nullptr || target_out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (verify_row15_witness && !plan.has_witness) {
        return LYNX_UNSUPPORTED;
    }
    const ByteSpan out_spans[2] = {
        {target_out, shard_bytes},
        {out_subpackets_read, (out_subpackets_read != nullptr) ? sizeof(uint64_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(shards[j], shard_bytes, out_spans, 2u)) {
            return LYNX_OVERLAP;
        }
    }

    const uint32_t a_star = plan.node_group[target];
    uint64_t total_read = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        total_read += (plan.node_group[j] == a_star) ? plan.alpha : (plan.alpha / kDftM);
    }

    static constexpr size_t kChunk = 64u;
    if (verify_row15_witness) {
        const uint8_t bf15 = plan.beta_pow15[target];
        uint8_t witness_acc[kChunk];
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            if (!eval_predicate_ce(plan.dims, w, a_star)) {
                continue;
            }
            for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
                const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
                memset(witness_acc, 0, len);
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    if (j == target) {
                        continue;
                    }
                    const uint8_t coef = static_cast<uint8_t>(plan.beta_pow15[j] ^ bf15);
                    if (coef == 0u) {
                        continue;
                    }
                    const uint32_t gj = plan.node_group[j];
                    const uint32_t phys = phys_of_log_fast(plan, gj, w);
                    const uint8_t* src = shards[j] + static_cast<size_t>(phys) * subpacket_bytes + off;
                    for (size_t i = 0u; i < len; ++i) {
                        witness_acc[i] = static_cast<uint8_t>(witness_acc[i] ^ gf8_mul(coef, src[i]));
                    }
                }
                for (size_t i = 0u; i < len; ++i) {
                    if (witness_acc[i] != 0u) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
    }

    uint8_t coef_tbl[kDftM][kMaxNodes];
    const uint8_t inv_bf = gf8_inv(plan.beta[target]);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        const uint8_t ratio = gf8_mul(plan.beta[j], inv_bf);
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < kDftM; ++row) {
            coef_tbl[row][j] = cur;
            cur = gf8_mul(cur, ratio);
        }
    }

    for (uint32_t w_t = 0u; w_t < plan.alpha; ++w_t) {
        uint32_t z_t[3];
        unpack_coords_ce(plan.dims, w_t, z_t);

        uint32_t row = 0u;
        uint32_t z_eq[3] = {z_t[0], z_t[1], z_t[2]};
        if (a_star < plan.dims) {
            row = z_t[a_star];
            z_eq[a_star] = 0u;
        } else {
            const uint32_t s = (plan.dims == 2u) ? (z_t[0] + z_t[1]) : (z_t[0] + z_t[1] + z_t[2]);
            row = (kDftM - (s % kDftM)) % kDftM;
        }
        const uint32_t w_eq = pack_coords(plan.dims, z_eq);
        const uint32_t p_dst = phys_of_log_fast(plan, a_star, w_t);
        uint8_t* dst_base = target_out + static_cast<size_t>(p_dst) * subpacket_bytes;
        memset(dst_base, 0, subpacket_bytes);

        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            const uint32_t gj = plan.node_group[j];
            const uint32_t ws = shift_logical_w(plan.dims, w_eq, gj, row);
            const uint32_t phys = phys_of_log_fast(plan, gj, ws);
            const uint8_t* src = shards[j] + static_cast<size_t>(phys) * subpacket_bytes;
            const uint8_t c = coef_tbl[row][j];
            if (c == 1u) {
                for (size_t i = 0u; i < subpacket_bytes; ++i) {
                    dst_base[i] = static_cast<uint8_t>(dst_base[i] ^ src[i]);
                }
            } else {
                for (size_t i = 0u; i < subpacket_bytes; ++i) {
                    dst_base[i] = static_cast<uint8_t>(dst_base[i] ^ gf8_mul(c, src[i]));
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult dft_range_repair_row0_15(const DftPlan& plan,
                                    uint32_t target,
                                    uint32_t excluded_node,
                                    uint32_t logical_w,
                                    const uint8_t* const* helper_subpkts_at_w,
                                    uint8_t* out_subpkt,
                                    size_t subpacket_bytes,
                                    uint32_t* out_helpers_used) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (!plan.has_witness) {
        return LYNX_UNSUPPORTED;
    }
    if (target >= plan.n || excluded_node >= plan.n || logical_w >= plan.alpha ||
        helper_subpkts_at_w == nullptr || out_subpkt == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const uint8_t bf15 = plan.beta_pow15[target];
    const uint8_t bx15 = plan.beta_pow15[excluded_node];
    const uint8_t denom = static_cast<uint8_t>(bf15 ^ bx15);
    if (denom == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    const ByteSpan out_spans[2] = {
        {out_subpkt, subpacket_bytes},
        {out_helpers_used, (out_helpers_used != nullptr) ? sizeof(uint32_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {helper_subpkts_at_w, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }

    uint32_t helpers_used = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target || plan.beta_pow15[j] == bx15) {
            continue;
        }
        if (helper_subpkts_at_w[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(helper_subpkts_at_w[j], subpacket_bytes, out_spans, 2u)) {
            return LYNX_OVERLAP;
        }
        ++helpers_used;
    }

    const uint8_t inv_denom = gf8_inv(denom);
    memset(out_subpkt, 0, subpacket_bytes);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target || plan.beta_pow15[j] == bx15) {
            continue;
        }
        const uint8_t coef = gf8_mul(static_cast<uint8_t>(plan.beta_pow15[j] ^ bx15), inv_denom);
        const uint8_t* src = helper_subpkts_at_w[j];
        for (size_t i = 0u; i < subpacket_bytes; ++i) {
            out_subpkt[i] = static_cast<uint8_t>(out_subpkt[i] ^ gf8_mul(coef, src[i]));
        }
    }
    if (out_helpers_used != nullptr) {
        *out_helpers_used = helpers_used;
    }
    return LYNX_SUCCESS;
}

LynxResult dft_decode_erasures(const DftPlan& plan,
                               uint8_t* const* shards,
                               const uint32_t* erasure_pos,
                               uint32_t erasure_count,
                               size_t subpacket_bytes,
                               void* scratch,
                               size_t scratch_bytes) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr || (erasure_count > 0u && erasure_pos == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    if (erasure_count == 0u) {
        return dft_verify(plan, shards, subpacket_bytes);
    }

    const size_t req_scratch = dft_scratch_bytes(plan);
    if (scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (scratch_bytes < req_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t seen[kMaxNodes];
    memset(seen, 0, sizeof(seen));
    uint32_t eras_local[kDftMaxGroupSize];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t p = erasure_pos[i];
        if (p >= plan.n || seen[p] != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        seen[p] = 1u;
        eras_local[i] = p;
    }
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)},
        {erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t)},
    };
    if (span_overlaps_any(scratch, req_scratch, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(scratch, req_scratch, shards[j], shard_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t ei = eras_local[i];
        if (span_overlaps_any(shards[ei], shard_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j != ei && spans_overlap(shards[ei], shard_bytes, shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t inv_bytes = static_cast<size_t>(plan.alpha) *
                             static_cast<size_t>(plan.r) *
                             static_cast<size_t>(plan.r);
    const size_t lane_buf = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha);

    uint8_t* inv_tables   = base;
    uint8_t* synd_spatial = inv_tables + inv_bytes;
    uint8_t* synd_spec    = synd_spatial + lane_buf;
    uint8_t* rec_spec     = synd_spec + lane_buf;
    uint8_t* rec_spatial  = rec_spec + lane_buf;

    if (!build_erasure_inverses(plan, eras_local, erasure_count, inv_tables)) {
        return LYNX_INTERNAL_ERROR;
    }

    for (size_t b = 0u; b < subpacket_bytes; ++b) {
        solve_erasure_lane(plan, shards, eras_local, erasure_count, subpacket_bytes, b,
                           inv_tables, synd_spatial, synd_spec, rec_spec, rec_spatial);
        if (!verify_lane_direct(plan, shards, subpacket_bytes, b,
                                eras_local, erasure_count, rec_spatial)) {
            return LYNX_INTEGRITY_FAILURE;
        }
        if (subpacket_bytes == 1u) {
            for (uint32_t i = 0u; i < erasure_count; ++i) {
                const uint32_t node = eras_local[i];
                const uint32_t gj = plan.node_group[node];
                for (uint32_t w = 0u; w < plan.alpha; ++w) {
                    const uint32_t phys = phys_of_log_fast(plan, gj, w);
                    shards[node][phys] = rec_spatial[static_cast<size_t>(i) * plan.alpha + w];
                }
            }
            return LYNX_SUCCESS;
        }
    }

    for (size_t b = 0u; b < subpacket_bytes; ++b) {
        solve_erasure_lane(plan, shards, eras_local, erasure_count, subpacket_bytes, b,
                           inv_tables, synd_spatial, synd_spec, rec_spec, rec_spatial);
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint32_t node = eras_local[i];
            const uint32_t gj = plan.node_group[node];
            uint8_t* dst = shards[node];
            const uint8_t* src_row = rec_spatial + static_cast<size_t>(i) * plan.alpha;
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                const uint32_t phys = phys_of_log_fast(plan, gj, w);
                dst[static_cast<size_t>(phys) * subpacket_bytes + b] = src_row[w];
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult dft_decode_bdd(const DftPlan& plan,
                          uint8_t* const* shards,
                          const uint32_t* erasure_pos,
                          uint32_t erasure_count,
                          size_t subpacket_bytes,
                          void* scratch,
                          size_t scratch_bytes,
                          uint32_t* out_err_pos,
                          uint32_t* out_err_count) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr || out_err_count == nullptr ||
        (erasure_count > 0u && erasure_pos == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req_scratch = dft_scratch_bytes(plan);
    if (scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (scratch_bytes < req_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    uint32_t eras_local[kDftMaxGroupSize];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t p = erasure_pos[i];
        if (p >= plan.n || is_erased[p] != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        is_erased[p] = 1u;
        eras_local[i] = p;
    }
    const size_t max_err_slots = static_cast<size_t>((plan.r - erasure_count) / 2u);
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)},
        {erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t)},
    };
    const ByteSpan meta_out[3] = {
        {scratch, req_scratch},
        {out_err_count, sizeof(uint32_t)},
        {out_err_pos, (out_err_pos != nullptr) ? (max_err_slots * sizeof(uint32_t)) : 0u},
    };
    if (spans_pairwise_overlap(meta_out, 3u) ||
        spans_lists_overlap(meta_out, 3u, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(shards[j], shard_bytes, meta_out, 3u) ||
            span_overlaps_any(shards[j], shard_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < plan.n; ++i) {
        for (uint32_t j = i + 1u; j < plan.n; ++j) {
            if (spans_overlap(shards[i], shard_bytes, shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t inv_bytes = static_cast<size_t>(plan.alpha) *
                             static_cast<size_t>(plan.r) *
                             static_cast<size_t>(plan.r);
    const size_t lane_buf = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha);

    uint8_t* inv_tables   = base;
    uint8_t* synd_spatial = inv_tables + inv_bytes;
    uint8_t* synd_spec    = synd_spatial + lane_buf;
    uint8_t* rec_spec     = synd_spec + lane_buf;
    uint8_t* rec_spatial  = rec_spec + lane_buf;

    uint8_t err_seen[kMaxNodes];
    memset(err_seen, 0, sizeof(err_seen));

    uint8_t x_k[kMaxNodes];
    uint8_t s_k[kDftMaxGroupSize];
    uint32_t local_err[kDftMaxGroupSize];

    for (size_t b = 0u; b < subpacket_bytes; ++b) {
        uint8_t beta_pow[kMaxNodes];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            beta_pow[j] = 1u;
        }
        for (uint32_t row = 0u; row < plan.r; ++row) {
            const uint32_t shift_r = row % kDftM;
            uint8_t* s_row = synd_spatial + static_cast<size_t>(row) * plan.alpha;
            memset(s_row, 0, plan.alpha);
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (is_erased[j] != 0u) {
                    continue;
                }
                const uint32_t gj = plan.node_group[j];
                const uint8_t coef = beta_pow[j];
                const uint8_t* shard_j = shards[j];
                for (uint32_t w = 0u; w < plan.alpha; ++w) {
                    const uint32_t ws = shift_logical_w(plan.dims, w, gj, shift_r);
                    const uint32_t phys = phys_of_log_fast(plan, gj, ws);
                    const uint8_t sym = shard_j[static_cast<size_t>(phys) * subpacket_bytes + b];
                    if (sym != 0u) {
                        s_row[w] = static_cast<uint8_t>(s_row[w] ^ gf8_mul(coef, sym));
                    }
                }
            }
            dft_nd_fwd(plan.dims, s_row, synd_spec + static_cast<size_t>(row) * plan.alpha);
            for (uint32_t j = 0u; j < plan.n; ++j) {
                beta_pow[j] = gf8_mul(beta_pow[j], plan.beta[j]);
            }
        }

        for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
            bool nz = false;
            for (uint32_t row = 0u; row < plan.r; ++row) {
                const uint8_t sv = synd_spec[static_cast<size_t>(row) * plan.alpha + k_idx];
                s_k[row] = sv;
                if (sv != 0u) {
                    nz = true;
                }
            }
            if (!nz) {
                continue;
            }
            uint32_t k_coords[3];
            unpack_coords_ce(plan.dims, k_idx, k_coords);
            for (uint32_t j = 0u; j < plan.n; ++j) {
                x_k[j] = freq_eval_point(plan, j, k_coords);
            }
            uint32_t local_cnt = 0u;
            if (!grs_bdd_gf8(plan.n, plan.r, x_k, s_k, eras_local, erasure_count,
                             local_err, nullptr, &local_cnt, nullptr)) {
                return LYNX_UNCORRECTABLE;
            }
            for (uint32_t i = 0u; i < local_cnt; ++i) {
                err_seen[local_err[i]] = 1u;
            }
        }
    }

    uint32_t err_pos[kDftMaxGroupSize];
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

    uint32_t union_pos[kDftMaxGroupSize];
    uint32_t union_count = 0u;
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        union_pos[union_count++] = eras_local[i];
    }
    for (uint32_t i = 0u; i < err_count; ++i) {
        union_pos[union_count++] = err_pos[i];
    }

    if (union_count == 0u) {
        if (dft_verify(plan, shards, subpacket_bytes) != LYNX_SUCCESS) {
            return LYNX_UNCORRECTABLE;
        }
        *out_err_count = 0u;
        return LYNX_SUCCESS;
    }

    if (!build_erasure_inverses(plan, union_pos, union_count, inv_tables)) {
        return LYNX_INTERNAL_ERROR;
    }

    uint8_t actually_changed[kDftMaxGroupSize];
    memset(actually_changed, 0, sizeof(actually_changed));

    for (size_t b = 0u; b < subpacket_bytes; ++b) {
        solve_erasure_lane(plan, shards, union_pos, union_count, subpacket_bytes, b,
                           inv_tables, synd_spatial, synd_spec, rec_spec, rec_spatial);
        if (!verify_lane_direct(plan, shards, subpacket_bytes, b,
                                union_pos, union_count, rec_spatial)) {
            return LYNX_UNCORRECTABLE;
        }
        for (uint32_t i = 0u; i < err_count; ++i) {
            const uint32_t node = err_pos[i];
            const uint32_t gj = plan.node_group[node];
            const uint8_t* rec_row = rec_spatial + static_cast<size_t>(erasure_count + i) * plan.alpha;
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                const uint32_t phys = phys_of_log_fast(plan, gj, w);
                if (shards[node][static_cast<size_t>(phys) * subpacket_bytes + b] != rec_row[w]) {
                    actually_changed[i] = 1u;
                    break;
                }
            }
        }
        if (subpacket_bytes == 1u) {
            uint32_t real_pos[kDftMaxGroupSize];
            uint32_t real_cnt = 0u;
            for (uint32_t i = 0u; i < err_count; ++i) {
                if (actually_changed[i] != 0u) {
                    real_pos[real_cnt++] = err_pos[i];
                }
            }
            if (2u * real_cnt + erasure_count > plan.r) {
                return LYNX_UNCORRECTABLE;
            }
            for (uint32_t i = 0u; i < union_count; ++i) {
                const uint32_t node = union_pos[i];
                const uint32_t gj = plan.node_group[node];
                const uint8_t* rec_row = rec_spatial + static_cast<size_t>(i) * plan.alpha;
                for (uint32_t w = 0u; w < plan.alpha; ++w) {
                    const uint32_t phys = phys_of_log_fast(plan, gj, w);
                    shards[node][phys] = rec_row[w];
                }
            }
            if (out_err_pos != nullptr && real_cnt > 0u) {
                memcpy(out_err_pos, real_pos, static_cast<size_t>(real_cnt) * sizeof(uint32_t));
            }
            *out_err_count = real_cnt;
            return LYNX_SUCCESS;
        }
    }

    uint32_t real_pos[kDftMaxGroupSize];
    uint32_t real_cnt = 0u;
    for (uint32_t i = 0u; i < err_count; ++i) {
        if (actually_changed[i] != 0u) {
            real_pos[real_cnt++] = err_pos[i];
        }
    }
    if (2u * real_cnt + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    for (size_t b = 0u; b < subpacket_bytes; ++b) {
        solve_erasure_lane(plan, shards, union_pos, union_count, subpacket_bytes, b,
                           inv_tables, synd_spatial, synd_spec, rec_spec, rec_spatial);
        for (uint32_t i = 0u; i < union_count; ++i) {
            const uint32_t node = union_pos[i];
            const uint32_t gj = plan.node_group[node];
            uint8_t* dst = shards[node];
            const uint8_t* rec_row = rec_spatial + static_cast<size_t>(i) * plan.alpha;
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                const uint32_t phys = phys_of_log_fast(plan, gj, w);
                dst[static_cast<size_t>(phys) * subpacket_bytes + b] = rec_row[w];
            }
        }
    }

    if (out_err_pos != nullptr && real_cnt > 0u) {
        memcpy(out_err_pos, real_pos, static_cast<size_t>(real_cnt) * sizeof(uint32_t));
    }
    *out_err_count = real_cnt;
    return LYNX_SUCCESS;
}

} // namespace cyclic
} // namespace lynx
