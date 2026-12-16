// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_gf.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {

namespace {

constexpr uint8_t gf8_mul_const(uint8_t a, uint8_t b) noexcept {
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

struct Gf8ExpTable {
    uint8_t v[512];
};

struct Gf8LogTable {
    uint8_t v[256];
};

struct Gf8InvTable {
    uint8_t v[256];
};

constexpr Gf8ExpTable make_gf8_exp() noexcept {
    Gf8ExpTable t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.v[i] = cur;
        t.v[i + 255u] = cur;
        cur = gf8_mul_const(cur, kGf8Gamma);
    }
    t.v[510] = t.v[0];
    t.v[511] = t.v[1];
    return t;
}

constexpr Gf8LogTable make_gf8_log() noexcept {
    Gf8LogTable t{};
    t.v[0] = 0u;
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.v[cur] = static_cast<uint8_t>(i);
        cur = gf8_mul_const(cur, kGf8Gamma);
    }
    return t;
}

constexpr Gf8InvTable make_gf8_inv() noexcept {
    const Gf8ExpTable exp_t = make_gf8_exp();
    const Gf8LogTable log_t = make_gf8_log();
    Gf8InvTable t{};
    t.v[0] = 0u;
    t.v[1] = 1u;
    for (uint32_t a = 2u; a < 256u; ++a) {
        t.v[a] = exp_t.v[255u - static_cast<uint32_t>(log_t.v[a])];
    }
    return t;
}

constexpr Gf8ExpTable kGf8ExpGen = make_gf8_exp();
constexpr Gf8LogTable kGf8LogGen = make_gf8_log();
constexpr Gf8InvTable kGf8InvGen = make_gf8_inv();

// Traits for internal local-linkage GRS BDD decoder (zero weak COMDAT).
struct Gf8Traits {
    using Elem = uint8_t;
    static Elem add(Elem a, Elem b) noexcept {
        return static_cast<Elem>(a ^ b);
    }
    static Elem mul(Elem a, Elem b) noexcept {
        return gf8_mul(a, b);
    }
    static Elem inv(Elem a) noexcept {
        return gf8_inv(a);
    }
    static Elem div(Elem a, Elem b) noexcept {
        return gf8_div(a, b);
    }
};


template <typename Field>
bool mat_inv_impl(const typename Field::Elem* mat,
                  typename Field::Elem* inv,
                  uint32_t n,
                  typename Field::Elem* work) noexcept {
    using Elem = typename Field::Elem;
    if (n == 0u) {
        return true;
    }
    if (n > kMaxNodes || mat == nullptr || inv == nullptr || work == nullptr) {
        return false;
    }
    const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(Elem);
    if (spans_overlap(mat, bytes, inv, bytes) ||
        spans_overlap(mat, bytes, work, bytes) ||
        spans_overlap(inv, bytes, work, bytes)) {
        return false;
    }
    memcpy(work, mat, bytes);
    memset(inv, 0, bytes);
    for (uint32_t i = 0u; i < n; ++i) {
        inv[static_cast<size_t>(i) * n + i] = static_cast<Elem>(1u);
    }

    for (uint32_t col = 0u; col < n; ++col) {
        uint32_t piv = col;
        while (piv < n && work[static_cast<size_t>(piv) * n + col] == 0u) {
            ++piv;
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            Elem* row_c = work + static_cast<size_t>(col) * n;
            Elem* row_p = work + static_cast<size_t>(piv) * n;
            Elem* inv_c = inv + static_cast<size_t>(col) * n;
            Elem* inv_p = inv + static_cast<size_t>(piv) * n;
            for (uint32_t j = 0u; j < n; ++j) {
                const Elem tw = row_c[j];
                row_c[j] = row_p[j];
                row_p[j] = tw;
                const Elem ti = inv_c[j];
                inv_c[j] = inv_p[j];
                inv_p[j] = ti;
            }
        }
        Elem* row_c = work + static_cast<size_t>(col) * n;
        Elem* inv_c = inv + static_cast<size_t>(col) * n;
        const Elem scale = Field::inv(row_c[col]);
        for (uint32_t j = col; j < n; ++j) {
            row_c[j] = Field::mul(row_c[j], scale);
        }
        for (uint32_t j = 0u; j < n; ++j) {
            inv_c[j] = Field::mul(inv_c[j], scale);
        }
        for (uint32_t row = 0u; row < n; ++row) {
            if (row == col) {
                continue;
            }
            Elem* row_r = work + static_cast<size_t>(row) * n;
            const Elem factor = row_r[col];
            if (factor == 0u) {
                continue;
            }
            Elem* inv_r = inv + static_cast<size_t>(row) * n;
            for (uint32_t j = col; j < n; ++j) {
                row_r[j] = Field::add(row_r[j], Field::mul(factor, row_c[j]));
            }
            for (uint32_t j = 0u; j < n; ++j) {
                inv_r[j] = Field::add(inv_r[j], Field::mul(factor, inv_c[j]));
            }
        }
    }
    return true;
}


int32_t poly_deg_gf8(const uint8_t* p, uint32_t max_len) noexcept {
    for (int32_t i = static_cast<int32_t>(max_len) - 1; i >= 0; --i) {
        if (p[static_cast<uint32_t>(i)] != 0u) {
            return i;
        }
    }
    return -1;
}

} // namespace

// Exported .rodata lookup arrays (zero .init_array, zero COMDAT).
const uint8_t kGf8Exp[512] = {
#define LYNX_EXP8(i) kGf8ExpGen.v[(i)]
#define LYNX_EXP8_8(b)                                                           \
    LYNX_EXP8((b) + 0), LYNX_EXP8((b) + 1), LYNX_EXP8((b) + 2), LYNX_EXP8((b) + 3), \
    LYNX_EXP8((b) + 4), LYNX_EXP8((b) + 5), LYNX_EXP8((b) + 6), LYNX_EXP8((b) + 7)
#define LYNX_EXP8_64(b)                                                          \
    LYNX_EXP8_8((b) + 0),  LYNX_EXP8_8((b) + 8),  LYNX_EXP8_8((b) + 16), LYNX_EXP8_8((b) + 24), \
    LYNX_EXP8_8((b) + 32), LYNX_EXP8_8((b) + 40), LYNX_EXP8_8((b) + 48), LYNX_EXP8_8((b) + 56)
    LYNX_EXP8_64(0),   LYNX_EXP8_64(64),  LYNX_EXP8_64(128), LYNX_EXP8_64(192),
    LYNX_EXP8_64(256), LYNX_EXP8_64(320), LYNX_EXP8_64(384), LYNX_EXP8_64(448)
#undef LYNX_EXP8_64
#undef LYNX_EXP8_8
#undef LYNX_EXP8
};

const uint8_t kGf8Log[256] = {
#define LYNX_LOG8(i) kGf8LogGen.v[(i)]
#define LYNX_LOG8_8(b)                                                           \
    LYNX_LOG8((b) + 0), LYNX_LOG8((b) + 1), LYNX_LOG8((b) + 2), LYNX_LOG8((b) + 3), \
    LYNX_LOG8((b) + 4), LYNX_LOG8((b) + 5), LYNX_LOG8((b) + 6), LYNX_LOG8((b) + 7)
#define LYNX_LOG8_64(b)                                                          \
    LYNX_LOG8_8((b) + 0),  LYNX_LOG8_8((b) + 8),  LYNX_LOG8_8((b) + 16), LYNX_LOG8_8((b) + 24), \
    LYNX_LOG8_8((b) + 32), LYNX_LOG8_8((b) + 40), LYNX_LOG8_8((b) + 48), LYNX_LOG8_8((b) + 56)
    LYNX_LOG8_64(0), LYNX_LOG8_64(64), LYNX_LOG8_64(128), LYNX_LOG8_64(192)
#undef LYNX_LOG8_64
#undef LYNX_LOG8_8
#undef LYNX_LOG8
};

const uint8_t kGf8Inv[256] = {
#define LYNX_INV8(i) kGf8InvGen.v[(i)]
#define LYNX_INV8_8(b)                                                           \
    LYNX_INV8((b) + 0), LYNX_INV8((b) + 1), LYNX_INV8((b) + 2), LYNX_INV8((b) + 3), \
    LYNX_INV8((b) + 4), LYNX_INV8((b) + 5), LYNX_INV8((b) + 6), LYNX_INV8((b) + 7)
#define LYNX_INV8_64(b)                                                          \
    LYNX_INV8_8((b) + 0),  LYNX_INV8_8((b) + 8),  LYNX_INV8_8((b) + 16), LYNX_INV8_8((b) + 24), \
    LYNX_INV8_8((b) + 32), LYNX_INV8_8((b) + 40), LYNX_INV8_8((b) + 48), LYNX_INV8_8((b) + 56)
    LYNX_INV8_64(0), LYNX_INV8_64(64), LYNX_INV8_64(128), LYNX_INV8_64(192)
#undef LYNX_INV8_64
#undef LYNX_INV8_8
#undef LYNX_INV8
};

uint8_t gf8_pow(uint8_t a, uint32_t e) noexcept {
    if (e == 0u) {
        return 1u;
    }
    if (a == 0u) {
        return 0u;
    }
    const uint32_t exp_idx = (static_cast<uint32_t>(kGf8Log[a]) * (e % 255u)) % 255u;
    return kGf8Exp[exp_idx];
}


bool gf8_mat_inv(const uint8_t* mat, uint8_t* inv, uint32_t n, uint8_t* work) noexcept {
    return mat_inv_impl<Gf8Traits>(mat, inv, n, work);
}


E16 e16_zero() noexcept {
    E16 r{};
    return r;
}

E16 e16_one() noexcept {
    E16 r{};
    r.c[0] = 1u;
    return r;
}

E16 e16_from_scalar(uint8_t s) noexcept {
    E16 r{};
    r.c[0] = s;
    return r;
}

E16 e16_gamma() noexcept {
    E16 r{};
    r.c[0] = 1u;
    r.c[1] = 1u;
    return r;
}

bool e16_is_zero(const E16& a) noexcept {
    uint8_t acc = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        acc = static_cast<uint8_t>(acc | a.c[i]);
    }
    return acc == 0u;
}

bool e16_eq(const E16& a, const E16& b) noexcept {
    uint8_t diff = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(a.c[i] ^ b.c[i]));
    }
    return diff == 0u;
}

E16 e16_add(const E16& a, const E16& b) noexcept {
    E16 r{};
    for (uint32_t i = 0u; i < 16u; ++i) {
        r.c[i] = static_cast<uint8_t>(a.c[i] ^ b.c[i]);
    }
    return r;
}

E16 e16_scale(uint8_t s, const E16& a) noexcept {
    E16 r{};
    if (s == 0u) {
        return r;
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        r.c[i] = gf8_mul(s, a.c[i]);
    }
    return r;
}

E16 e16_mul_z(const E16& a) noexcept {
    E16 r{};
    const uint8_t top = a.c[15];
    r.c[0] = 0u;
    for (uint32_t i = 1u; i < 16u; ++i) {
        r.c[i] = a.c[i - 1u];
    }
    if (top != 0u) {
        r.c[0] = static_cast<uint8_t>(r.c[0] ^ gf8_mul(kE16Const, top));
        r.c[1] = static_cast<uint8_t>(r.c[1] ^ top);
        r.c[3] = static_cast<uint8_t>(r.c[3] ^ top);
    }
    return r;
}

E16 e16_mul_gamma(const E16& a) noexcept {
    return e16_add(a, e16_mul_z(a));
}

E16 e16_mul(const E16& a, const E16& b) noexcept {
    uint8_t prod[31];
    memset(prod, 0, sizeof(prod));
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t ai = a.c[i];
        if (ai == 0u) {
            continue;
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
            if (b.c[j] != 0u) {
                prod[i + j] = static_cast<uint8_t>(prod[i + j] ^ gf8_mul(ai, b.c[j]));
            }
        }
    }
    for (int32_t d = 30; d >= 16; --d) {
        const uint8_t c = prod[static_cast<uint32_t>(d)];
        if (c == 0u) {
            continue;
        }
        const uint32_t s = static_cast<uint32_t>(d - 16);
        prod[s] = static_cast<uint8_t>(prod[s] ^ gf8_mul(kE16Const, c));
        prod[s + 1u] = static_cast<uint8_t>(prod[s + 1u] ^ c);
        prod[s + 3u] = static_cast<uint8_t>(prod[s + 3u] ^ c);
    }
    E16 out{};
    memcpy(out.c, prod, 16u);
    return out;
}

bool e16_inv(const E16& a, E16* out) noexcept {
    if (out == nullptr || e16_is_zero(a)) {
        return false;
    }
    uint8_t r0[17];
    uint8_t r1[17];
    uint8_t t0[17];
    uint8_t t1[17];
    memset(r0, 0, sizeof(r0));
    memset(r1, 0, sizeof(r1));
    memset(t0, 0, sizeof(t0));
    memset(t1, 0, sizeof(t1));

    r0[0] = kE16Const;
    r0[1] = 1u;
    r0[3] = 1u;
    r0[16] = 1u;
    memcpy(r1, a.c, 16u);
    t1[0] = 1u;

    while (poly_deg_gf8(r1, 17u) >= 0) {
        const int32_t d1 = poly_deg_gf8(r1, 17u);
        uint8_t q[17];
        uint8_t rem[17];
        memset(q, 0, sizeof(q));
        memcpy(rem, r0, sizeof(rem));

        const uint8_t lead1_inv = gf8_inv(r1[static_cast<uint32_t>(d1)]);
        int32_t dr = poly_deg_gf8(rem, 17u);
        while (dr >= d1) {
            const uint32_t shift = static_cast<uint32_t>(dr - d1);
            const uint8_t factor = gf8_mul(rem[static_cast<uint32_t>(dr)], lead1_inv);
            q[shift] = static_cast<uint8_t>(q[shift] ^ factor);
            for (int32_t j = 0; j <= d1; ++j) {
                const uint32_t uj = static_cast<uint32_t>(j);
                if (r1[uj] != 0u) {
                    rem[shift + uj] = static_cast<uint8_t>(
                        rem[shift + uj] ^ gf8_mul(factor, r1[uj]));
                }
            }
            dr = poly_deg_gf8(rem, 17u);
        }

        uint8_t t2[17];
        memcpy(t2, t0, sizeof(t2));
        for (uint32_t i = 0u; i < 17u; ++i) {
            if (q[i] == 0u) {
                continue;
            }
            for (uint32_t j = 0u; i + j < 17u; ++j) {
                if (t1[j] != 0u) {
                    t2[i + j] = static_cast<uint8_t>(t2[i + j] ^ gf8_mul(q[i], t1[j]));
                }
            }
        }

        memcpy(r0, r1, sizeof(r0));
        memcpy(r1, rem, sizeof(r1));
        memcpy(t0, t1, sizeof(t0));
        memcpy(t1, t2, sizeof(t1));
    }

    if (poly_deg_gf8(r0, 17u) != 0 || r0[0] == 0u) {
        return false;
    }
    const uint8_t norm_inv = gf8_inv(r0[0]);
    for (uint32_t i = 0u; i < 16u; ++i) {
        out->c[i] = gf8_mul(t0[i], norm_inv);
    }
    return true;
}



} // namespace cyclic
} // namespace lynx
