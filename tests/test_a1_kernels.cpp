/*
 * test_a1_kernels.cpp — Exhaustive Bit-Exact 7-ISA Differential Tests for
 * GF(2^8) (0x11D) and GF(2^16) (GF(2^8)[u]/(u^2+u+0x20)) Linear-Algebra Kernels.
 */

#include "core/lynx_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr std::size_t kGuard = 64u;
constexpr uint8_t     kCanary = 0xA5u;

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31u);
}

void fill_rand(uint8_t* buf, std::size_t n, uint64_t& rng) noexcept {
    for (std::size_t i = 0u; i < n; ++i) {
        buf[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
    }
}

uint8_t ref_gf8_mul(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (unsigned i = 0u; i < 8u; ++i) {
        if ((b & 1u) != 0u) {
            r = static_cast<uint8_t>(r ^ a);
        }
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) {
            a = static_cast<uint8_t>(a ^ 0x1Du);
        }
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

uint16_t ref_gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t c0 = static_cast<uint8_t>(
        ref_gf8_mul(a0, b0) ^ ref_gf8_mul(0x20u, ref_gf8_mul(a1, b1)));
    const uint8_t c1 = static_cast<uint8_t>(
        ref_gf8_mul(a0, b1) ^ ref_gf8_mul(a1, b0) ^ ref_gf8_mul(a1, b1));
    return static_cast<uint16_t>(static_cast<uint16_t>(c0) | (static_cast<uint16_t>(c1) << 8u));
}

uint32_t ref_gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>((a >> 16u) & 0xFFFFu);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>((b >> 16u) & 0xFFFFu);
    const uint16_t c0 = static_cast<uint16_t>(
        ref_gf16_mul(a0, b0) ^ ref_gf16_mul(0x2000u, ref_gf16_mul(a1, b1)));
    const uint16_t c1 = static_cast<uint16_t>(
        ref_gf16_mul(a0, b1) ^ ref_gf16_mul(a1, b0) ^ ref_gf16_mul(a1, b1));
    return static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16u);
}

bool check_canaries(const std::vector<uint8_t>& buf, std::size_t off, std::size_t len, const char* tag) {
    for (std::size_t i = 0u; i < off; ++i) {
        if (buf[i] != kCanary) {
            std::fprintf(stderr, "FAIL [%s]: pre-canary corrupted at %zu (got 0x%02x)\n", tag, i, buf[i]);
            return false;
        }
    }
    for (std::size_t i = off + len; i < buf.size(); ++i) {
        if (buf[i] != kCanary) {
            std::fprintf(stderr, "FAIL [%s]: post-canary corrupted at %zu (got 0x%02x)\n", tag, i, buf[i]);
            return false;
        }
    }
    return true;
}

const char* isa_name(LynxCpuIsa isa) noexcept {
    switch (isa) {
        case LYNX_ISA_SCALAR:      return "SCALAR";
        case LYNX_ISA_SSSE3:       return "SSSE3";
        case LYNX_ISA_AVX2:        return "AVX2";
        case LYNX_ISA_AVX2_GFNI:   return "AVX2_GFNI";
        case LYNX_ISA_AVX512:      return "AVX512";
        case LYNX_ISA_AVX512_GFNI: return "AVX512_GFNI";
        case LYNX_ISA_NEON:        return "NEON";
        default:                   return "UNKNOWN";
    }
}

uint16_t gf16_pow_via_kernel(const lynx_internal::KernelTable& kt, uint16_t base, uint32_t exp) noexcept {
    uint8_t acc[2] = {1u, 0u};
    uint8_t cur[2] = {
        static_cast<uint8_t>(base & 0xFFu),
        static_cast<uint8_t>((base >> 8u) & 0xFFu)
    };
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            const uint16_t c = static_cast<uint16_t>(
                static_cast<uint16_t>(cur[0]) | (static_cast<uint16_t>(cur[1]) << 8u));
            kt.gf16_mul(acc, acc, c, 2u);
        }
        const uint16_t c = static_cast<uint16_t>(
            static_cast<uint16_t>(cur[0]) | (static_cast<uint16_t>(cur[1]) << 8u));
        kt.gf16_mul(cur, cur, c, 2u);
        exp >>= 1u;
    }
    return static_cast<uint16_t>(static_cast<uint16_t>(acc[0]) | (static_cast<uint16_t>(acc[1]) << 8u));
}

bool test_tables() {
    for (unsigned c = 0u; c < 256u; ++c) {
        const uint8_t cb = static_cast<uint8_t>(c);
        if (lynx_internal::kGf8Tables.x20[c] != ref_gf8_mul(0x20u, cb)) {
            std::fprintf(stderr, "FAIL: kGf8Tables.x20[%u] mismatch\n", c);
            return false;
        }
        for (unsigned x = 0u; x < 256u; ++x) {
            const uint8_t xb = static_cast<uint8_t>(x);
            const uint8_t got = static_cast<uint8_t>(
                lynx_internal::kGf8Tables.lo[c][xb & 0x0Fu] ^
                lynx_internal::kGf8Tables.hi[c][xb >> 4u]);
            const uint8_t want = ref_gf8_mul(cb, xb);
            if (got != want) {
                std::fprintf(stderr, "FAIL: kGf8Tables mul(%u,%u) got %u want %u\n", c, x, got, want);
                return false;
            }
            /* Verify VGF2P8AFFINEQB 64-bit matrix mul_mat_11d[c] on all 65,536 pairs! */
            const uint64_t mat = lynx_internal::kGf8Tables.mul_mat_11d[c];
            uint8_t aff_got = 0u;
            for (unsigned k = 0u; k < 8u; ++k) {
                const uint8_t row = static_cast<uint8_t>((mat >> (8u * k)) & 0xFFu);
                uint8_t v = static_cast<uint8_t>(row & xb);
                v ^= static_cast<uint8_t>(v >> 4u);
                v ^= static_cast<uint8_t>(v >> 2u);
                v ^= static_cast<uint8_t>(v >> 1u);
                aff_got |= static_cast<uint8_t>((v & 1u) << (7u - k));
            }
            if (aff_got != want) {
                std::fprintf(stderr, "FAIL: mul_mat_11d[%u](%u) got %u want %u\n", c, x, aff_got, want);
                return false;
            }
        }
    }
    /* Exhaustive 65,536-pair + 256-inverse verification of self-inverse kPascalIso11B11D! */
    auto eval_aff8 = [](uint8_t x, uint64_t mat) noexcept -> uint8_t {
        uint8_t out = 0u;
        for (unsigned k = 0u; k < 8u; ++k) {
            uint8_t v = static_cast<uint8_t>(((mat >> (8u * k)) & 0xFFu) & x);
            v ^= static_cast<uint8_t>(v >> 4u);
            v ^= static_cast<uint8_t>(v >> 2u);
            v ^= static_cast<uint8_t>(v >> 1u);
            out |= static_cast<uint8_t>((v & 1u) << (7u - k));
        }
        return out;
    };
    auto mul_11b = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
        uint8_t r = 0u;
        for (unsigned i = 0u; i < 8u; ++i) {
            if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
            const bool hi = (a & 0x80u) != 0u;
            a = static_cast<uint8_t>(a << 1u);
            if (hi) a = static_cast<uint8_t>(a ^ 0x1Bu);
            b = static_cast<uint8_t>(b >> 1u);
        }
        return r;
    };
    for (unsigned a = 0u; a < 256u; ++a) {
        const uint8_t ab = static_cast<uint8_t>(a);
        const uint8_t ta = eval_aff8(ab, lynx_internal::kPascalIso11B11D);
        if (eval_aff8(ta, lynx_internal::kPascalIso11B11D) != ab) {
            std::fprintf(stderr, "FAIL: kPascalIso11B11D not self-inverse at %u\n", a);
            return false;
        }
        for (unsigned b = 0u; b < 256u; ++b) {
            const uint8_t bb = static_cast<uint8_t>(b);
            const uint8_t tb = eval_aff8(bb, lynx_internal::kPascalIso11B11D);
            const uint8_t got_11d = eval_aff8(mul_11b(ta, tb), lynx_internal::kPascalIso11B11D);
            if (got_11d != ref_gf8_mul(ab, bb)) {
                std::fprintf(stderr, "FAIL: kPascalIso11B11D mul(%u,%u) mismatch\n", a, b);
                return false;
            }
        }
    }
    return true;
}

bool test_isa_tier(const lynx_internal::KernelTable& kt, const lynx_internal::KernelTable& ref_kt) {
    uint64_t rng = UINT64_C(0x123456789ABCDEF0) ^ (static_cast<uint64_t>(kt.isa) * 997u);

    /* 1. Frozen GF(2^16) tower powers over GF(2^8) 0x11D. */
    const uint16_t g16 = 0x0104u;
    if (gf16_pow_via_kernel(kt, g16, 15u) != 0x63F3u ||
        gf16_pow_via_kernel(kt, g16, 255u) != 0xA40Fu ||
        gf16_pow_via_kernel(kt, g16, 4369u) != 0x0098u ||
        gf16_pow_via_kernel(kt, g16, 65535u) != 0x0001u) {
        std::fprintf(stderr, "FAIL [%s]: frozen GF(2^16) tower powers mismatch\n", isa_name(kt.isa));
        return false;
    }

    /* 2. Exhaustive 256x256 GF(2^8) mul verification on 256-byte ramp. */
    std::vector<uint8_t> ramp(256u);
    for (std::size_t i = 0u; i < 256u; ++i) {
        ramp[i] = static_cast<uint8_t>(i);
    }
    std::vector<uint8_t> out_256(256u);
    for (unsigned c = 0u; c < 256u; ++c) {
        kt.gf8_mul(out_256.data(), ramp.data(), static_cast<uint8_t>(c), 256u);
        for (unsigned x = 0u; x < 256u; ++x) {
            if (out_256[x] != ref_gf8_mul(static_cast<uint8_t>(c), static_cast<uint8_t>(x))) {
                std::fprintf(stderr, "FAIL [%s]: gf8_mul(%u,%u) mismatch\n", isa_name(kt.isa), c, x);
                return false;
            }
        }
    }

    /* 3. Sweep ALL remainders 0..63 + large lengths + independent alignment offsets + exact aliases. */
    std::vector<std::size_t> lengths;
    for (std::size_t r = 0u; r <= 65u; ++r) {
        lengths.push_back(r);
    }
    const std::size_t extra_lengths[] = {
        127u, 128u, 129u, 255u, 258u, 513u, 4095u, 4096u, 4097u, 8322u
    };
    for (const std::size_t el : extra_lengths) {
        lengths.push_back(el);
    }
    const std::size_t aligns[] = {0u, 1u, 3u, 7u};
    const uint8_t gf8_coeffs[] = {0u, 1u, 2u, 0x1Bu, 0x20u, 0x29u, 0x80u, 0xE1u, 0xFFu};
    const uint16_t gf16_coeffs[] = {0x0000u, 0x0001u, 0x0002u, 0x0020u, 0x0100u, 0x0108u, 0x0051u, 0x203Au, 0xF414u, 0xFFFFu};

    for (const std::size_t len : lengths) {
        /* Sweep all 4 alignment offsets independently for key boundary lengths, else rotate. */
        const bool sweep_all_aligns = (len <= 65u && (len <= 3u || (len % 16u) <= 1u || (len % 16u) == 15u)) ||
                                      len == 129u || len == 4097u;
        const std::size_t al_begin = sweep_all_aligns ? 0u : (len % 4u);
        const std::size_t al_end   = sweep_all_aligns ? 4u : (al_begin + 1u);

        for (std::size_t ai = al_begin; ai < al_end; ++ai) {
            const std::size_t al = aligns[ai];
            const std::size_t off = kGuard + al;
            const std::size_t total = off + len + kGuard;

            std::vector<uint8_t> s0(total, kCanary), s1(total, kCanary), s2(total, kCanary), s3(total, kCanary);
            std::vector<uint8_t> init_d(total, kCanary);
            fill_rand(s0.data() + off, len, rng);
            fill_rand(s1.data() + off, len, rng);
            fill_rand(s2.data() + off, len, rng);
            fill_rand(s3.data() + off, len, rng);
            fill_rand(init_d.data() + off, len, rng);

            /* 3a. xor_acc */
            {
                std::vector<uint8_t> got = init_d;
                std::vector<uint8_t> want = init_d;
                kt.xor_acc(got.data() + off, s0.data() + off, len);
                ref_kt.xor_acc(want.data() + off, s0.data() + off, len);
                if (got != want || !check_canaries(got, off, len, "xor_acc")) {
                    std::fprintf(stderr, "FAIL [%s]: xor_acc len=%zu al=%zu\n", isa_name(kt.isa), len, al);
                    return false;
                }
                /* In-place dst == src -> zeroes */
                std::vector<uint8_t> self_buf = init_d;
                kt.xor_acc(self_buf.data() + off, self_buf.data() + off, len);
                for (std::size_t i = 0u; i < len; ++i) {
                    if (self_buf[off + i] != 0u) {
                        std::fprintf(stderr, "FAIL [%s]: xor_acc self len=%zu\n", isa_name(kt.isa), len);
                        return false;
                    }
                }
                if (!check_canaries(self_buf, off, len, "xor_acc_self")) return false;
            }

            /* 3b. xor_diff (disjoint, dst == a, dst == b, a == b) */
            {
                std::vector<uint8_t> got(total, kCanary);
                std::vector<uint8_t> want(total, kCanary);
                kt.xor_diff(s0.data() + off, s1.data() + off, got.data() + off, len);
                ref_kt.xor_diff(s0.data() + off, s1.data() + off, want.data() + off, len);
                if (got != want || !check_canaries(got, off, len, "xor_diff")) {
                    std::fprintf(stderr, "FAIL [%s]: xor_diff len=%zu\n", isa_name(kt.isa), len);
                    return false;
                }
                std::vector<uint8_t> inplace_a = s0;
                kt.xor_diff(inplace_a.data() + off, s1.data() + off, inplace_a.data() + off, len);
                if (inplace_a != want || !check_canaries(inplace_a, off, len, "xor_diff_dst_a")) {
                    std::fprintf(stderr, "FAIL [%s]: xor_diff dst==a len=%zu\n", isa_name(kt.isa), len);
                    return false;
                }
                std::vector<uint8_t> inplace_b = s1;
                kt.xor_diff(s0.data() + off, inplace_b.data() + off, inplace_b.data() + off, len);
                if (inplace_b != want || !check_canaries(inplace_b, off, len, "xor_diff_dst_b")) {
                    std::fprintf(stderr, "FAIL [%s]: xor_diff dst==b len=%zu\n", isa_name(kt.isa), len);
                    return false;
                }
                std::vector<uint8_t> self_ab(total, kCanary);
                kt.xor_diff(s0.data() + off, s0.data() + off, self_ab.data() + off, len);
                for (std::size_t i = 0u; i < len; ++i) {
                    if (self_ab[off + i] != 0u) return false;
                }
            }

            /* 3c. gf8_mul & gf8_muladd (disjoint + exact alias dst == src) */
            for (const uint8_t coeff : gf8_coeffs) {
                std::vector<uint8_t> got(total, kCanary);
                std::vector<uint8_t> want(total, kCanary);
                kt.gf8_mul(got.data() + off, s0.data() + off, coeff, len);
                ref_kt.gf8_mul(want.data() + off, s0.data() + off, coeff, len);
                if (got != want || !check_canaries(got, off, len, "gf8_mul")) {
                    std::fprintf(stderr, "FAIL [%s]: gf8_mul c=0x%02x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }
                std::vector<uint8_t> inplace = s0;
                kt.gf8_mul(inplace.data() + off, inplace.data() + off, coeff, len);
                if (inplace != want || !check_canaries(inplace, off, len, "gf8_mul_inplace")) {
                    std::fprintf(stderr, "FAIL [%s]: gf8_mul inplace c=0x%02x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }

                got = init_d;
                want = init_d;
                kt.gf8_muladd(got.data() + off, s0.data() + off, coeff, len);
                ref_kt.gf8_muladd(want.data() + off, s0.data() + off, coeff, len);
                if (got != want || !check_canaries(got, off, len, "gf8_muladd")) {
                    std::fprintf(stderr, "FAIL [%s]: gf8_muladd c=0x%02x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }
                /* Exact alias dst == src on gf8_muladd vs independent reference */
                std::vector<uint8_t> ma_alias = init_d;
                std::vector<uint8_t> ma_want = init_d;
                kt.gf8_muladd(ma_alias.data() + off, ma_alias.data() + off, coeff, len);
                ref_kt.gf8_muladd(ma_want.data() + off, init_d.data() + off, coeff, len);
                if (ma_alias != ma_want || !check_canaries(ma_alias, off, len, "gf8_muladd_alias")) {
                    std::fprintf(stderr, "FAIL [%s]: gf8_muladd dst==src c=0x%02x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }
            }

            /* 3d. gf8_muladd_2way & gf8_muladd_4way (disjoint + all dst == src_k aliases!) */
            {
                const uint8_t c0 = gf8_coeffs[(len + 1u) % 9u];
                const uint8_t c1 = gf8_coeffs[(len + 4u) % 9u];
                const uint8_t c2 = gf8_coeffs[(len + 6u) % 9u];
                const uint8_t c3 = gf8_coeffs[(len + 8u) % 9u];

                std::vector<uint8_t> got = init_d;
                std::vector<uint8_t> want = init_d;
                kt.gf8_muladd_2way(got.data() + off, s0.data() + off, c0, s1.data() + off, c1, len);
                ref_kt.gf8_muladd_2way(want.data() + off, s0.data() + off, c0, s1.data() + off, c1, len);
                if (got != want || !check_canaries(got, off, len, "gf8_muladd_2way")) {
                    std::fprintf(stderr, "FAIL [%s]: gf8_muladd_2way len=%zu\n", isa_name(kt.isa), len);
                    return false;
                }
                /* dst == src0, dst == src1 */
                std::vector<uint8_t> a2_0 = s0, w2_0 = s0;
                kt.gf8_muladd_2way(a2_0.data() + off, a2_0.data() + off, c0, s1.data() + off, c1, len);
                ref_kt.gf8_muladd_2way(w2_0.data() + off, s0.data() + off, c0, s1.data() + off, c1, len);
                if (a2_0 != w2_0 || !check_canaries(a2_0, off, len, "gf8_muladd_2way_alias0")) return false;
                std::vector<uint8_t> a2_1 = s1, w2_1 = s1;
                kt.gf8_muladd_2way(a2_1.data() + off, s0.data() + off, c0, a2_1.data() + off, c1, len);
                ref_kt.gf8_muladd_2way(w2_1.data() + off, s0.data() + off, c0, s1.data() + off, c1, len);
                if (a2_1 != w2_1 || !check_canaries(a2_1, off, len, "gf8_muladd_2way_alias1")) return false;

                got = init_d;
                want = init_d;
                kt.gf8_muladd_4way(
                    got.data() + off,
                    s0.data() + off, c0, s1.data() + off, c1,
                    s2.data() + off, c2, s3.data() + off, c3, len);
                ref_kt.gf8_muladd_4way(
                    want.data() + off,
                    s0.data() + off, c0, s1.data() + off, c1,
                    s2.data() + off, c2, s3.data() + off, c3, len);
                if (got != want || !check_canaries(got, off, len, "gf8_muladd_4way")) {
                    std::fprintf(stderr, "FAIL [%s]: gf8_muladd_4way len=%zu\n", isa_name(kt.isa), len);
                    return false;
                }
                /* dst == src0, src1, src2, src3 */
                for (unsigned which = 0u; which < 4u; ++which) {
                    const std::vector<uint8_t>& base_s = (which == 0u) ? s0 : (which == 1u) ? s1 : (which == 2u) ? s2 : s3;
                    std::vector<uint8_t> a4 = base_s;
                    std::vector<uint8_t> w4 = base_s;
                    kt.gf8_muladd_4way(
                        a4.data() + off,
                        (which == 0u ? a4.data() : s0.data()) + off, c0,
                        (which == 1u ? a4.data() : s1.data()) + off, c1,
                        (which == 2u ? a4.data() : s2.data()) + off, c2,
                        (which == 3u ? a4.data() : s3.data()) + off, c3, len);
                    ref_kt.gf8_muladd_4way(
                        w4.data() + off,
                        s0.data() + off, c0, s1.data() + off, c1,
                        s2.data() + off, c2, s3.data() + off, c3, len);
                    if (a4 != w4 || !check_canaries(a4, off, len, "gf8_muladd_4way_alias")) {
                        std::fprintf(stderr, "FAIL [%s]: gf8_muladd_4way dst==src%u len=%zu\n", isa_name(kt.isa), which, len);
                        return false;
                    }
                }
            }

            /* 3e. gf16_mul & gf16_muladd (verifies odd trailing byte untouched + exact alias dst == src!) */
            const std::size_t even_len = len & ~std::size_t(1u);
            for (const uint16_t coeff : gf16_coeffs) {
                std::vector<uint8_t> got(total, kCanary);
                std::vector<uint8_t> want(total, kCanary);
                kt.gf16_mul(got.data() + off, s0.data() + off, coeff, len);
                ref_kt.gf16_mul(want.data() + off, s0.data() + off, coeff, len);
                for (std::size_t j = 0u; j < even_len; j += 2u) {
                    const uint16_t x = static_cast<uint16_t>(
                        static_cast<uint16_t>(s0[off + j]) |
                        (static_cast<uint16_t>(s0[off + j + 1u]) << 8u));
                    const uint16_t y = ref_gf16_mul(coeff, x);
                    if (got[off + j] != static_cast<uint8_t>(y & 0xFFu) ||
                        got[off + j + 1u] != static_cast<uint8_t>(y >> 8u)) {
                        std::fprintf(stderr, "FAIL [%s]: gf16_mul ref check c=0x%04x len=%zu j=%zu\n",
                                     isa_name(kt.isa), coeff, len, j);
                        return false;
                    }
                }
                if (got != want || !check_canaries(got, off, even_len, "gf16_mul")) {
                    std::fprintf(stderr, "FAIL [%s]: gf16_mul c=0x%04x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }
                std::vector<uint8_t> inplace = s0;
                if ((len & 1u) != 0u) {
                    inplace[off + even_len] = kCanary;
                }
                kt.gf16_mul(inplace.data() + off, inplace.data() + off, coeff, len);
                if (inplace != want || !check_canaries(inplace, off, even_len, "gf16_mul_inplace")) {
                    std::fprintf(stderr, "FAIL [%s]: gf16_mul inplace c=0x%04x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }

                got = init_d;
                want = init_d;
                if ((len & 1u) != 0u) {
                    got[off + even_len] = kCanary;
                    want[off + even_len] = kCanary;
                }
                kt.gf16_muladd(got.data() + off, s0.data() + off, coeff, len);
                ref_kt.gf16_muladd(want.data() + off, s0.data() + off, coeff, len);
                if (got != want || !check_canaries(got, off, even_len, "gf16_muladd")) {
                    std::fprintf(stderr, "FAIL [%s]: gf16_muladd c=0x%04x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }
                /* Exact alias dst == src on gf16_muladd */
                std::vector<uint8_t> g16_al = init_d;
                std::vector<uint8_t> g16_w  = init_d;
                if ((len & 1u) != 0u) {
                    g16_al[off + even_len] = kCanary;
                    g16_w[off + even_len]  = kCanary;
                }
                kt.gf16_muladd(g16_al.data() + off, g16_al.data() + off, coeff, len);
                ref_kt.gf16_muladd(g16_w.data() + off, init_d.data() + off, coeff, len);
                if (g16_al != g16_w || !check_canaries(g16_al, off, even_len, "gf16_muladd_alias")) {
                    std::fprintf(stderr, "FAIL [%s]: gf16_muladd dst==src c=0x%04x len=%zu\n", isa_name(kt.isa), coeff, len);
                    return false;
                }
            }
        }
    }

    /* 4. gf8_matvec differential tests across shapes, accumulate modes, sparse/zero rows & strip boundaries. */
    struct Shape { std::size_t rows; std::size_t cols; };
    const Shape shapes8[] = {
        {0u, 4u}, {4u, 0u}, {1u, 1u}, {1u, 7u}, {2u, 5u},
        {3u, 8u}, {4u, 4u}, {5u, 9u}, {7u, 13u}
    };
    const std::size_t mv_lens8[] = {0u, 1u, 17u, 63u, 64u, 65u, 129u, 4096u, 4225u};

    for (const Shape sh : shapes8) {
        std::vector<uint8_t> mat(sh.rows * sh.cols);
        fill_rand(mat.data(), mat.size(), rng);
        /* Inject explicit 0 and 1 entries to exercise fast paths + all-zero row. */
        if (sh.rows >= 5u && sh.cols >= 4u) {
            for (std::size_t c = 0u; c < sh.cols; ++c) mat[4u * sh.cols + c] = 0u;
            mat[0u] = 0u;
            mat[1u] = 1u;
        }
        for (const std::size_t len : mv_lens8) {
            const std::size_t off = kGuard + (len % 5u);
            const std::size_t total = off + len + kGuard;
            std::vector<std::vector<uint8_t>> in_vecs(sh.cols, std::vector<uint8_t>(total, kCanary));
            std::vector<const uint8_t*> in_ptrs(sh.cols);
            for (std::size_t c = 0u; c < sh.cols; ++c) {
                fill_rand(in_vecs[c].data() + off, len, rng);
                in_ptrs[c] = in_vecs[c].data() + off;
            }
            for (const bool acc : {false, true}) {
                std::vector<std::vector<uint8_t>> got_vecs(sh.rows, std::vector<uint8_t>(total, kCanary));
                std::vector<std::vector<uint8_t>> want_vecs(sh.rows, std::vector<uint8_t>(total, kCanary));
                std::vector<uint8_t*> got_ptrs(sh.rows), want_ptrs(sh.rows);
                for (std::size_t r = 0u; r < sh.rows; ++r) {
                    fill_rand(got_vecs[r].data() + off, len, rng);
                    want_vecs[r] = got_vecs[r];
                    got_ptrs[r]  = got_vecs[r].data() + off;
                    want_ptrs[r] = want_vecs[r].data() + off;
                }
                kt.gf8_matvec(mat.data(), sh.rows, sh.cols,
                              in_ptrs.empty() ? nullptr : in_ptrs.data(),
                              got_ptrs.empty() ? nullptr : got_ptrs.data(),
                              len, acc);
                ref_kt.gf8_matvec(mat.data(), sh.rows, sh.cols,
                                  in_ptrs.empty() ? nullptr : in_ptrs.data(),
                                  want_ptrs.empty() ? nullptr : want_ptrs.data(),
                                  len, acc);
                for (std::size_t r = 0u; r < sh.rows; ++r) {
                    if (got_vecs[r] != want_vecs[r] || !check_canaries(got_vecs[r], off, len, "gf8_matvec")) {
                        std::fprintf(stderr, "FAIL [%s]: gf8_matvec %zux%zu len=%zu acc=%d row=%zu\n",
                                     isa_name(kt.isa), sh.rows, sh.cols, len, acc ? 1 : 0, r);
                        return false;
                    }
                }
            }
        }
    }

    /* 5. gf16_matvec differential tests across shapes, odd lengths, accumulate modes & strip boundaries. */
    const Shape shapes16[] = {
        {0u, 4u}, {4u, 0u}, {1u, 1u}, {2u, 5u}, {3u, 6u}, {4u, 8u}, {5u, 7u}
    };
    const std::size_t mv_lens16[] = {
        0u, 1u, 2u, 3u, 17u, 30u, 31u, 32u, 33u, 34u,
        63u, 64u, 65u, 66u, 127u, 128u, 129u, 130u, 4096u, 4097u, 4226u
    };

    for (const Shape sh : shapes16) {
        std::vector<uint16_t> mat(sh.rows * sh.cols);
        for (std::size_t i = 0u; i < mat.size(); ++i) {
            mat[i] = static_cast<uint16_t>(splitmix64(rng) & 0xFFFFu);
        }
        if (sh.rows >= 4u && sh.cols >= 3u) {
            for (std::size_t c = 0u; c < sh.cols; ++c) mat[3u * sh.cols + c] = 0u;
            mat[0u] = 0u;
            mat[1u] = 1u;
            mat[2u] = 0x0108u;
        }
        for (const std::size_t len : mv_lens16) {
            const std::size_t even_len = len & ~std::size_t(1u);
            const std::size_t off = kGuard + (len % 5u);
            const std::size_t total = off + len + kGuard;
            std::vector<std::vector<uint8_t>> in_vecs(sh.cols, std::vector<uint8_t>(total, kCanary));
            std::vector<const uint8_t*> in_ptrs(sh.cols);
            for (std::size_t c = 0u; c < sh.cols; ++c) {
                fill_rand(in_vecs[c].data() + off, len, rng);
                in_ptrs[c] = in_vecs[c].data() + off;
            }
            for (const bool acc : {false, true}) {
                std::vector<std::vector<uint8_t>> got_vecs(sh.rows, std::vector<uint8_t>(total, kCanary));
                std::vector<std::vector<uint8_t>> want_vecs(sh.rows, std::vector<uint8_t>(total, kCanary));
                std::vector<uint8_t*> got_ptrs(sh.rows), want_ptrs(sh.rows);
                for (std::size_t r = 0u; r < sh.rows; ++r) {
                    fill_rand(got_vecs[r].data() + off, even_len, rng);
                    want_vecs[r] = got_vecs[r];
                    got_ptrs[r]  = got_vecs[r].data() + off;
                    want_ptrs[r] = want_vecs[r].data() + off;
                }
                kt.gf16_matvec(mat.data(), sh.rows, sh.cols,
                               in_ptrs.empty() ? nullptr : in_ptrs.data(),
                               got_ptrs.empty() ? nullptr : got_ptrs.data(),
                               len, acc);
                ref_kt.gf16_matvec(mat.data(), sh.rows, sh.cols,
                                   in_ptrs.empty() ? nullptr : in_ptrs.data(),
                                   want_ptrs.empty() ? nullptr : want_ptrs.data(),
                                   len, acc);
                for (std::size_t r = 0u; r < sh.rows; ++r) {
                    if (got_vecs[r] != want_vecs[r] || !check_canaries(got_vecs[r], off, even_len, "gf16_matvec")) {
                        std::fprintf(stderr, "FAIL [%s]: gf16_matvec %zux%zu len=%zu acc=%d row=%zu\n",
                                     isa_name(kt.isa), sh.rows, sh.cols, len, acc ? 1 : 0, r);
                        return false;
                    }
                }
            }
        }
    }

    /* 6. Sparse all-zero columns with nullptr inputs (MUST never dereference on vector OR scalar tails!). */
    const std::size_t sparse_lens[] = {1u, 3u, 15u, 17u, 31u, 33u, 63u, 64u, 65u, 129u};
    for (const std::size_t len : sparse_lens) {
        const std::size_t off = kGuard + (len % 4u);
        const std::size_t total = off + len + kGuard;
        /* 6a. All-zero 1x1 and 5x4 matrices with ALL inputs == nullptr */
        {
            const uint8_t z8[20]{};
            const uint16_t z16[20]{};
            const uint8_t* null_ins[4] = {nullptr, nullptr, nullptr, nullptr};
            std::vector<std::vector<uint8_t>> o8(5u, std::vector<uint8_t>(total, kCanary));
            std::vector<std::vector<uint8_t>> o16(5u, std::vector<uint8_t>(total, kCanary));
            uint8_t* p8[5]{};
            uint8_t* p16[5]{};
            for (std::size_t r = 0u; r < 5u; ++r) {
                fill_rand(o8[r].data() + off, len, rng);
                fill_rand(o16[r].data() + off, len & ~std::size_t(1u), rng);
                p8[r]  = o8[r].data() + off;
                p16[r] = o16[r].data() + off;
            }
            /* Verify 1x1 all-zero sparse results BEFORE running 5x4! */
            kt.gf8_matvec(z8, 1u, 1u, null_ins, p8, len, false);
            kt.gf16_matvec(z16, 1u, 1u, null_ins, p16, len, false);
            for (std::size_t i = 0u; i < len; ++i) {
                if (o8[0][off + i] != 0u) return false;
            }
            for (std::size_t i = 0u; i < (len & ~std::size_t(1u)); ++i) {
                if (o16[0][off + i] != 0u) return false;
            }
            if (!check_canaries(o8[0], off, len, "gf8_sparse_zero_1x1") ||
                !check_canaries(o16[0], off, len & ~std::size_t(1u), "gf16_sparse_zero_1x1")) {
                return false;
            }

            fill_rand(o8[0].data() + off, len, rng);
            fill_rand(o16[0].data() + off, len & ~std::size_t(1u), rng);
            kt.gf8_matvec(z8, 5u, 4u, null_ins, p8, len, false);
            kt.gf16_matvec(z16, 5u, 4u, null_ins, p16, len, false);
            for (std::size_t r = 0u; r < 5u; ++r) {
                for (std::size_t i = 0u; i < len; ++i) {
                    if (o8[r][off + i] != 0u) return false;
                }
                for (std::size_t i = 0u; i < (len & ~std::size_t(1u)); ++i) {
                    if (o16[r][off + i] != 0u) return false;
                }
                if (!check_canaries(o8[r], off, len, "gf8_sparse_zero") ||
                    !check_canaries(o16[r], off, len & ~std::size_t(1u), "gf16_sparse_zero")) {
                    return false;
                }
            }
        }
        /* 6b. Mixed 5x6 sparse matrix where cols {0, 2, 5} are identically zero and nullptr */
        {
            const std::size_t rows = 5u, cols = 6u;
            std::vector<uint8_t> m8(rows * cols, 0u);
            std::vector<uint16_t> m16(rows * cols, 0u);
            std::vector<std::vector<uint8_t>> in_vecs(cols, std::vector<uint8_t>(total, kCanary));
            const uint8_t* in_ptrs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
            for (const std::size_t c : {std::size_t(1u), std::size_t(3u), std::size_t(4u)}) {
                fill_rand(in_vecs[c].data() + off, len, rng);
                in_ptrs[c] = in_vecs[c].data() + off;
                for (std::size_t r = 0u; r < rows; ++r) {
                    m8[r * cols + c]  = static_cast<uint8_t>((splitmix64(rng) % 255u) + 1u);
                    m16[r * cols + c] = static_cast<uint16_t>((splitmix64(rng) % 65535u) + 1u);
                }
            }
            for (const bool acc : {false, true}) {
                std::vector<std::vector<uint8_t>> got8(rows, std::vector<uint8_t>(total, kCanary));
                std::vector<std::vector<uint8_t>> want8(rows, std::vector<uint8_t>(total, kCanary));
                std::vector<std::vector<uint8_t>> got16(rows, std::vector<uint8_t>(total, kCanary));
                std::vector<std::vector<uint8_t>> want16(rows, std::vector<uint8_t>(total, kCanary));
                uint8_t* pg8[5]{}; uint8_t* pw8[5]{};
                uint8_t* pg16[5]{}; uint8_t* pw16[5]{};
                for (std::size_t r = 0u; r < rows; ++r) {
                    fill_rand(got8[r].data() + off, len, rng);
                    want8[r] = got8[r];
                    fill_rand(got16[r].data() + off, len & ~std::size_t(1u), rng);
                    want16[r] = got16[r];
                    pg8[r] = got8[r].data() + off; pw8[r] = want8[r].data() + off;
                    pg16[r] = got16[r].data() + off; pw16[r] = want16[r].data() + off;
                }
                kt.gf8_matvec(m8.data(), rows, cols, in_ptrs, pg8, len, acc);
                ref_kt.gf8_matvec(m8.data(), rows, cols, in_ptrs, pw8, len, acc);
                kt.gf16_matvec(m16.data(), rows, cols, in_ptrs, pg16, len, acc);
                ref_kt.gf16_matvec(m16.data(), rows, cols, in_ptrs, pw16, len, acc);
                for (std::size_t r = 0u; r < rows; ++r) {
                    if (got8[r] != want8[r] || got16[r] != want16[r]) {
                        std::fprintf(stderr, "FAIL [%s]: sparse null-col matvec len=%zu acc=%d\n",
                                     isa_name(kt.isa), len, acc ? 1 : 0);
                        return false;
                    }
                }
            }
        }
    }

    /* 7. Checked matvec disjointness enforcement (P1-1: rejects input/output & output/output overlap with 0 mutations). */
    {
        std::vector<uint8_t> buf_a(128u, 0x01u), buf_b(128u, 0x02u), buf_out(128u, 0xAAu);
        const std::vector<uint8_t> snap_b = buf_b;
        const std::vector<uint8_t> snap_out = buf_out;
        const uint8_t  m8_12[2]  = {1u, 1u};
        const uint16_t m16_12[2] = {1u, 1u};
        const uint8_t* ins[2]    = {buf_a.data(), buf_b.data()};

        /* Exact P1-1 trigger: outputs[0] == inputs[1] */
        uint8_t* alias_in[1] = {buf_b.data()};
        if (lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, 2u, ins, alias_in, 64u, false) != LYNX_OVERLAP ||
            buf_b != snap_b ||
            lynx_internal::gf16_matvec_checked(&kt, m16_12, 1u, 2u, ins, alias_in, 64u, false) != LYNX_OVERLAP ||
            buf_b != snap_b) {
            std::fprintf(stderr, "FAIL [%s]: matvec_checked failed to reject outputs[0]==inputs[1]\n", isa_name(kt.isa));
            return false;
        }

        /* Partial overlap: outputs[0] + 1 overlaps inputs[1] */
        uint8_t* partial_in[1] = {buf_b.data() + 1u};
        if (lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, 2u, ins, partial_in, 64u, false) != LYNX_OVERLAP ||
            buf_b != snap_b ||
            lynx_internal::gf16_matvec_checked(&kt, m16_12, 1u, 2u, ins, partial_in, 64u, false) != LYNX_OVERLAP ||
            buf_b != snap_b) {
            std::fprintf(stderr, "FAIL [%s]: matvec_checked failed to reject partial input/output overlap\n", isa_name(kt.isa));
            return false;
        }

        /* Output/output overlap: outputs[0] overlaps outputs[1] */
        const uint8_t  m8_22[4]  = {1u, 2u, 3u, 4u};
        const uint16_t m16_22[4] = {1u, 2u, 3u, 4u};
        uint8_t* alias_out[2] = {buf_out.data(), buf_out.data() + 8u};
        if (lynx_internal::gf8_matvec_checked(&kt, m8_22, 2u, 2u, ins, alias_out, 64u, false) != LYNX_OVERLAP ||
            buf_out != snap_out ||
            lynx_internal::gf16_matvec_checked(&kt, m16_22, 2u, 2u, ins, alias_out, 64u, false) != LYNX_OVERLAP ||
            buf_out != snap_out) {
            std::fprintf(stderr, "FAIL [%s]: matvec_checked failed to reject output/output overlap\n", isa_name(kt.isa));
            return false;
        }

        /* Sparse zero column aliased to output IS permitted; verify actual computed output values! */
        const uint8_t  m8_sp[2]  = {0x02u, 0x00u};
        const uint16_t m16_sp[2] = {0x0108u, 0x0000u};
        std::vector<uint8_t> sp_out8(64u), sp_want8(64u);
        std::vector<uint8_t> sp_out16(64u), sp_want16(64u);
        const uint8_t* sp_ins8[2]  = {buf_a.data(), sp_out8.data()};
        const uint8_t* sp_ins16[2] = {buf_a.data(), sp_out16.data()};
        uint8_t* sp_p8[1]  = {sp_out8.data()};
        uint8_t* sp_p16[1] = {sp_out16.data()};
        uint8_t* sp_w8[1]  = {sp_want8.data()};
        uint8_t* sp_w16[1] = {sp_want16.data()};
        for (const bool acc : {false, true}) {
            /* [A1-R3-P2-3] Re-seed destinations inside each iteration so GF(2) acc != 0x00. */
            std::fill(sp_out8.begin(), sp_out8.end(), uint8_t(0x55u));
            std::fill(sp_want8.begin(), sp_want8.end(), uint8_t(0x55u));
            std::fill(sp_out16.begin(), sp_out16.end(), uint8_t(0x66u));
            std::fill(sp_want16.begin(), sp_want16.end(), uint8_t(0x66u));
            if (lynx_internal::gf8_matvec_checked(&kt, m8_sp, 1u, 2u, sp_ins8, sp_p8, 64u, acc) != LYNX_SUCCESS ||
                lynx_internal::gf16_matvec_checked(&kt, m16_sp, 1u, 2u, sp_ins16, sp_p16, 64u, acc) != LYNX_SUCCESS) {
                std::fprintf(stderr, "FAIL [%s]: matvec_checked rejected valid sparse zero-col alias\n", isa_name(kt.isa));
                return false;
            }
            ref_kt.gf8_matvec(m8_sp, 1u, 2u, sp_ins8, sp_w8, 64u, acc);
            ref_kt.gf16_matvec(m16_sp, 1u, 2u, sp_ins16, sp_w16, 64u, acc);
            const uint8_t expect8 = acc ? 0x57u : 0x02u;
            const uint8_t expect16_lo = acc ? 0x4Eu : 0x28u;
            const uint8_t expect16_hi = acc ? 0x6Eu : 0x08u;
            if (sp_out8 != sp_want8 || sp_out16 != sp_want16 ||
                sp_out8[0] != expect8 || sp_out16[0] != expect16_lo || sp_out16[1] != expect16_hi) {
                std::fprintf(stderr, "FAIL [%s]: matvec_checked output value mismatch acc=%d\n", isa_name(kt.isa), acc ? 1 : 0);
                return false;
            }
        }

        /* 7a. [A1-P1-1 / A1-R3-P1-1 / A1-R3-P2-4] Outputs overlapping KernelTable, matrix, inputs[], or outputs[] -> LYNX_OVERLAP + 0 mutations! */
        {
            lynx_internal::KernelTable mut_kt = kt;
            unsigned char kt_snap[sizeof(lynx_internal::KernelTable)];
            std::memcpy(kt_snap, &mut_kt, sizeof(kt_snap));
            uint8_t* out_on_kt8[1]  = {reinterpret_cast<uint8_t*>(&mut_kt.gf8_matvec)};
            uint8_t* out_on_kt16[1] = {reinterpret_cast<uint8_t*>(&mut_kt.gf16_matvec)};
            if (lynx_internal::gf8_matvec_checked(&mut_kt, nullptr, 1u, 0u, nullptr, out_on_kt8, sizeof(mut_kt.gf8_matvec), false) != LYNX_OVERLAP ||
                std::memcmp(&mut_kt, kt_snap, sizeof(kt_snap)) != 0 ||
                lynx_internal::gf16_matvec_checked(&mut_kt, nullptr, 1u, 0u, nullptr, out_on_kt16, sizeof(mut_kt.gf16_matvec), false) != LYNX_OVERLAP ||
                std::memcmp(&mut_kt, kt_snap, sizeof(kt_snap)) != 0) {
                std::fprintf(stderr, "FAIL [%s]: matvec_checked KernelTable overlap\n", isa_name(kt.isa));
                return false;
            }

            uint8_t mut_m8[2] = {1u, 0u};
            unsigned char m8_snap[sizeof(mut_m8)];
            std::memcpy(m8_snap, mut_m8, sizeof(m8_snap));
            const uint8_t in_two[2] = {2u, 0u};
            const uint8_t* in_m8[2] = {in_two, nullptr};
            uint8_t* out_on_m8[1] = {&mut_m8[1]};
            if (lynx_internal::gf8_matvec_checked(&kt, mut_m8, 1u, 2u, in_m8, out_on_m8, 1u, false) != LYNX_OVERLAP ||
                std::memcmp(mut_m8, m8_snap, sizeof(m8_snap)) != 0) {
                std::fprintf(stderr, "FAIL [%s]: gf8 matvec_checked matrix overlap\n", isa_name(kt.isa));
                return false;
            }
            uint16_t mut_m16[2] = {1u, 0u};
            unsigned char m16_snap[sizeof(mut_m16)];
            std::memcpy(m16_snap, mut_m16, sizeof(m16_snap));
            uint8_t* out_on_m16[1] = {reinterpret_cast<uint8_t*>(&mut_m16[1])};
            if (lynx_internal::gf16_matvec_checked(&kt, mut_m16, 1u, 2u, in_m8, out_on_m16, 2u, false) != LYNX_OVERLAP ||
                std::memcmp(mut_m16, m16_snap, sizeof(m16_snap)) != 0) {
                std::fprintf(stderr, "FAIL [%s]: gf16 matvec_checked matrix overlap\n", isa_name(kt.isa));
                return false;
            }

            const uint8_t* in_desc[2] = {buf_a.data(), buf_b.data()};
            unsigned char in_desc_snap[sizeof(in_desc)];
            std::memcpy(in_desc_snap, in_desc, sizeof(in_desc_snap));
            uint8_t* out_on_in[1] = {reinterpret_cast<uint8_t*>(&in_desc[1])};
            if (lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, 2u, in_desc, out_on_in, sizeof(void*), false) != LYNX_OVERLAP ||
                std::memcmp(in_desc, in_desc_snap, sizeof(in_desc_snap)) != 0 ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 1u, 2u, in_desc, out_on_in, sizeof(void*), false) != LYNX_OVERLAP ||
                std::memcmp(in_desc, in_desc_snap, sizeof(in_desc_snap)) != 0) {
                std::fprintf(stderr, "FAIL [%s]: matvec_checked inputs[] metadata overlap\n", isa_name(kt.isa));
                return false;
            }

            uint8_t* out_desc[2] = {nullptr, buf_out.data()};
            out_desc[0] = reinterpret_cast<uint8_t*>(&out_desc[1]);
            unsigned char out_desc_snap[sizeof(out_desc)];
            std::memcpy(out_desc_snap, out_desc, sizeof(out_desc_snap));
            if (lynx_internal::gf8_matvec_checked(&kt, nullptr, 2u, 0u, nullptr, out_desc, sizeof(void*), false) != LYNX_OVERLAP ||
                std::memcmp(out_desc, out_desc_snap, sizeof(out_desc_snap)) != 0 ||
                buf_out != snap_out ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, 2u, 0u, nullptr, out_desc, sizeof(void*), false) != LYNX_OVERLAP ||
                std::memcmp(out_desc, out_desc_snap, sizeof(out_desc_snap)) != 0 ||
                buf_out != snap_out) {
                std::fprintf(stderr, "FAIL [%s]: matvec_checked outputs[] metadata overlap\n", isa_name(kt.isa));
                return false;
            }
        }

        /* 7b. [A1-P1-2 / A1-R3-P2-2] Dimension product, metadata byte-size & address-wrap overflow (SIZE_MAX-derived, 32/64-bit)! */
        {
            uint8_t* one_out[1] = {buf_out.data()};
            const std::size_t cols_entry_ovf = (SIZE_MAX / 16u) + 1u;
            const std::size_t cols_m16_ovf   = (SIZE_MAX / (16u * sizeof(*m16_12))) + 1u;
            const std::size_t cols_ptr_ovf   = (SIZE_MAX / sizeof(*ins)) + 1u;
            const std::size_t rows_ptr_ovf   = (SIZE_MAX / sizeof(*one_out)) + 1u;
            const std::size_t cols_in_wrap   = SIZE_MAX / sizeof(*ins);
            const std::size_t rows_out_wrap  = SIZE_MAX / sizeof(*one_out);
            const std::size_t cols_m8_wrap   = SIZE_MAX / (16u * sizeof(*m8_12));
            const std::size_t cols_m16_wrap  = SIZE_MAX / (16u * sizeof(*m16_12));
            if (lynx_internal::gf8_matvec_checked(&kt, m8_12, 16u, cols_entry_ovf, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 16u, cols_entry_ovf, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 16u, cols_m16_ovf, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, cols_ptr_ovf, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 1u, cols_ptr_ovf, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf8_matvec_checked(&kt, nullptr, rows_ptr_ovf, 0u, nullptr, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, rows_ptr_ovf, 0u, nullptr, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, cols_in_wrap, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 1u, cols_in_wrap, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf8_matvec_checked(&kt, nullptr, rows_out_wrap, 0u, nullptr, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, rows_out_wrap, 0u, nullptr, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf8_matvec_checked(&kt, m8_12, 16u, cols_m8_wrap, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 16u, cols_m16_wrap, ins, one_out, 2u, false) != LYNX_OVERFLOW ||
                lynx_internal::gf8_matvec_checked(&kt, nullptr, 1u, 0u, nullptr, one_out, SIZE_MAX, false) != LYNX_OVERFLOW ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, 1u, 0u, nullptr, one_out, SIZE_MAX, false) != LYNX_OVERFLOW ||
                buf_out != snap_out) {
                std::fprintf(stderr, "FAIL [%s]: matvec_checked overflow & address-wrap checks\n", isa_name(kt.isa));
                return false;
            }
        }

        /* 7c. [A1-P2-1 / A1-R3-P2-1 / A1-R3-P2-4] GF16 odd-length full-bytes disjointness (incl. bytes==1) with full snapshots! */
        {
            uint8_t odd_buf[8] = {0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u};
            unsigned char odd_snap[sizeof(odd_buf)];
            std::memcpy(odd_snap, odd_buf, sizeof(odd_snap));
            uint8_t* adj_out[2] = {odd_buf, odd_buf + 2u};
            if (lynx_internal::gf16_matvec_checked(&kt, nullptr, 2u, 0u, nullptr, adj_out, 3u, false) != LYNX_OVERLAP ||
                std::memcmp(odd_buf, odd_snap, sizeof(odd_snap)) != 0) {
                std::fprintf(stderr, "FAIL [%s]: gf16 odd-byte full-span overlap check\n", isa_name(kt.isa));
                return false;
            }
            /* [A1-R3-P2-1] bytes == 1 must enforce full validation (overlap & null rejection) and preserve byte when valid! */
            uint8_t one_b = 0x55u;
            uint8_t* dup_one[2] = {&one_b, &one_b};
            uint8_t* ok_one[1] = {&one_b};
            if (lynx_internal::gf16_matvec_checked(&kt, nullptr, 2u, 0u, nullptr, dup_one, 1u, false) != LYNX_OVERLAP ||
                one_b != 0x55u ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, 1u, 2u, nullptr, nullptr, 1u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, 1u, 0u, nullptr, ok_one, 1u, false) != LYNX_SUCCESS ||
                one_b != 0x55u) {
                std::fprintf(stderr, "FAIL [%s]: gf16 bytes==1 full-span contract\n", isa_name(kt.isa));
                return false;
            }
            /* Disjoint 3-byte buffers succeed and preserve trailing odd byte untouched! */
            uint8_t* disj_out[2] = {odd_buf, odd_buf + 3u};
            if (lynx_internal::gf16_matvec_checked(&kt, nullptr, 2u, 0u, nullptr, disj_out, 3u, false) != LYNX_SUCCESS ||
                odd_buf[0] != 0u || odd_buf[1] != 0u || odd_buf[2] != 0x33u ||
                odd_buf[3] != 0u || odd_buf[4] != 0u || odd_buf[5] != 0x66u ||
                odd_buf[6] != 0x77u || odd_buf[7] != 0x88u) {
                std::fprintf(stderr, "FAIL [%s]: gf16 odd-byte disjoint execution\n", isa_name(kt.isa));
                return false;
            }
        }

        /* 7d. [A1-P2-5 / A1-R3-P2-2] Checked-entrypoint null, no-work & kt==nullptr dispatch validation */
        {
            const uint8_t* null_active[2] = {buf_a.data(), nullptr};
            uint8_t* one_out[1] = {buf_out.data()};
            uint8_t* null_out_el[1] = {nullptr};
            std::vector<uint8_t> d8(16u, 0x55u), d16(16u, 0x66u);
            uint8_t* d8_p[1] = {d8.data()};
            uint8_t* d16_p[1] = {d16.data()};
            if (lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, 2u, ins, nullptr, 16u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf8_matvec_checked(&kt, nullptr, 1u, 2u, ins, one_out, 16u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, 2u, nullptr, one_out, 16u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, 2u, ins, null_out_el, 16u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf8_matvec_checked(&kt, m8_12, 1u, 2u, null_active, one_out, 16u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 1u, 2u, ins, nullptr, 16u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf16_matvec_checked(&kt, m16_12, 1u, 2u, null_active, one_out, 16u, false) != LYNX_INVALID_ARGUMENT ||
                lynx_internal::gf8_matvec_checked(&kt, nullptr, 0u, 2u, nullptr, nullptr, 16u, false) != LYNX_SUCCESS ||
                lynx_internal::gf8_matvec_checked(&kt, nullptr, 2u, 2u, nullptr, nullptr, 0u, false) != LYNX_SUCCESS ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, 0u, 2u, nullptr, nullptr, 16u, false) != LYNX_SUCCESS ||
                lynx_internal::gf16_matvec_checked(&kt, nullptr, 2u, 2u, nullptr, nullptr, 0u, false) != LYNX_SUCCESS ||
                lynx_internal::gf8_matvec_checked(nullptr, m8_sp, 1u, 2u, ins, d8_p, 16u, false) != LYNX_SUCCESS ||
                d8[0] != 0x02u ||
                lynx_internal::gf16_matvec_checked(nullptr, m16_sp, 1u, 2u, ins, d16_p, 16u, false) != LYNX_SUCCESS ||
                d16[0] != 0x28u || d16[1] != 0x08u) {
                std::fprintf(stderr, "FAIL [%s]: matvec_checked null/no-work/kt==nullptr checks\n", isa_name(kt.isa));
                return false;
            }
        }
    }

    /* 8. xor_multi_region differential tests (0..17 sources, boundaries, unaligned, canaries, self-alias). */
    {
        const std::size_t counts[] = {0u, 1u, 2u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 17u};
        const std::size_t lens[]   = {0u, 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 4095u, 4096u, 4161u};
        for (const std::size_t cnt : counts) {
            for (const std::size_t len : lens) {
                if (cnt > 9u && (len == 7u || len == 15u || len == 31u || len == 63u || len == 127u || len == 255u)) {
                    continue;
                }
                const std::size_t off   = kGuard + ((cnt + len) % 5u);
                const std::size_t total = off + len + kGuard;
                std::vector<std::vector<uint8_t>> srcs_v(cnt, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> srcs_p(cnt);
                for (std::size_t k = 0u; k < cnt; ++k) {
                    fill_rand(srcs_v[k].data() + off, len, rng);
                    srcs_p[k] = srcs_v[k].data() + off;
                }
                for (const bool acc : {false, true}) {
                    std::vector<uint8_t> got(total, kCanary), want(total, kCanary);
                    fill_rand(got.data() + off, len, rng);
                    want = got;
                    kt.xor_multi_region(got.data() + off, srcs_p.empty() ? nullptr : srcs_p.data(), cnt, len, acc);
                    ref_kt.xor_multi_region(want.data() + off, srcs_p.empty() ? nullptr : srcs_p.data(), cnt, len, acc);
                    if (got != want || !check_canaries(got, off, len, "xor_multi_region")) {
                        std::fprintf(stderr, "FAIL [%s]: xor_multi_region cnt=%zu len=%zu acc=%d\n",
                                     isa_name(kt.isa), cnt, len, acc ? 1 : 0);
                        return false;
                    }
                }
                /* Single-source self-alias: dst == srcs[0] */
                if (cnt == 1u) {
                    std::vector<uint8_t> s_copy = srcs_v[0];
                    const uint8_t* sp[1] = {s_copy.data() + off};
                    kt.xor_multi_region(s_copy.data() + off, sp, 1u, len, false);
                    if (s_copy != srcs_v[0] || !check_canaries(s_copy, off, len, "xor_multi_self_overwrite")) {
                        return false;
                    }
                    kt.xor_multi_region(s_copy.data() + off, sp, 1u, len, true);
                    for (std::size_t i = 0u; i < len; ++i) {
                        if (s_copy[off + i] != 0u) return false;
                    }
                    if (!check_canaries(s_copy, off, len, "xor_multi_self_acc")) return false;
                }
            }
        }
    }

    /* 9. gf8_lincomb & gf8_mul_add_batch (all-ones fast path, sparse nullptr cols, rows=0..8, cols=0..33). */
    {
        const std::size_t lc_counts[] = {0u, 1u, 2u, 3u, 4u, 7u, 8u, 9u, 16u, 17u};
        const std::size_t lc_lens[]   = {0u, 1u, 15u, 16u, 31u, 32u, 63u, 64u, 65u, 127u, 128u, 129u, 4095u, 4096u, 4161u};
        for (const std::size_t cnt : lc_counts) {
            for (const std::size_t len : lc_lens) {
                if (cnt > 9u && (len == 15u || len == 31u || len == 63u || len == 127u)) continue;
                const std::size_t off   = kGuard + ((cnt + len) % 5u);
                const std::size_t total = off + len + kGuard;
                std::vector<std::vector<uint8_t>> sv(cnt, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> sp(cnt, nullptr);
                std::vector<uint8_t> cf(cnt, 0u);
                for (std::size_t k = 0u; k < cnt; ++k) {
                    fill_rand(sv[k].data() + off, len, rng);
                    sp[k] = sv[k].data() + off;
                    cf[k] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
                }
                for (unsigned mode = 0u; mode < 3u; ++mode) {
                    std::vector<uint8_t> mcf = cf;
                    std::vector<const uint8_t*> msp = sp;
                    if (mode == 0u) {
                        for (std::size_t k = 0u; k < cnt; ++k) {
                            if (mcf[k] == 0u) msp[k] = nullptr;
                        }
                    } else if (mode == 1u) {
                        std::fill(mcf.begin(), mcf.end(), uint8_t(1u));
                    } else {
                        std::fill(mcf.begin(), mcf.end(), uint8_t(0u));
                        std::fill(msp.begin(), msp.end(), nullptr);
                    }
                    for (const bool acc : {false, true}) {
                        std::vector<uint8_t> got(total, kCanary), want(total, kCanary);
                        fill_rand(got.data() + off, len, rng);
                        want = got;
                        kt.gf8_lincomb(got.data() + off, msp.empty() ? nullptr : msp.data(), mcf.empty() ? nullptr : mcf.data(), cnt, len, acc);
                        ref_kt.gf8_lincomb(want.data() + off, msp.empty() ? nullptr : msp.data(), mcf.empty() ? nullptr : mcf.data(), cnt, len, acc);
                        if (got != want || !check_canaries(got, off, len, "gf8_lincomb")) {
                            std::fprintf(stderr, "FAIL [%s]: gf8_lincomb cnt=%zu len=%zu mode=%u acc=%d\n",
                                         isa_name(kt.isa), cnt, len, mode, acc ? 1 : 0);
                            return false;
                        }
                    }
                }
            }
        }

        const Shape b8_shapes[] = {
            {0u, 4u}, {4u, 0u}, {1u, 1u}, {1u, 9u}, {2u, 1u}, {2u, 4u}, {2u, 5u},
            {2u, 12u}, {3u, 3u}, {3u, 4u}, {3u, 7u}, {4u, 3u}, {4u, 4u}, {4u, 8u},
            {5u, 9u}, {7u, 11u}, {8u, 33u}
        };
        const std::size_t b8_lens[] = {0u, 1u, 17u, 63u, 64u, 65u, 127u, 128u, 129u, 2048u, 2113u, 4096u, 4161u};
        for (const Shape sh : b8_shapes) {
            std::vector<uint8_t> mat(sh.rows * sh.cols);
            fill_rand(mat.data(), mat.size(), rng);
            if (sh.cols >= 5u && sh.rows >= 2u) {
                for (std::size_t r = 0u; r < sh.rows; ++r) mat[r * sh.cols + 2u] = 0u;
            }
            if (sh.rows >= 5u && sh.cols >= 2u) {
                for (std::size_t c = 0u; c < sh.cols; ++c) mat[4u * sh.cols + c] = 0u;
            }
            for (const std::size_t len : b8_lens) {
                if (sh.cols >= 32u && (len == 17u || len == 63u || len == 127u || len == 2048u || len == 4096u)) continue;
                const std::size_t off   = kGuard + ((sh.rows + len) % 5u);
                const std::size_t total = off + len + kGuard;
                std::vector<std::vector<uint8_t>> iv(sh.cols, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> ip(sh.cols, nullptr);
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    bool col_nz = false;
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (mat[r * sh.cols + c] != 0u) { col_nz = true; break; }
                    }
                    if (col_nz) {
                        fill_rand(iv[c].data() + off, len, rng);
                        ip[c] = iv[c].data() + off;
                    }
                }
                for (const bool acc : {false, true}) {
                    std::vector<std::vector<uint8_t>> gv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<std::vector<uint8_t>> wv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<uint8_t*> gp(sh.rows), wp(sh.rows);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        fill_rand(gv[r].data() + off, len, rng);
                        wv[r] = gv[r];
                        gp[r] = gv[r].data() + off;
                        wp[r] = wv[r].data() + off;
                    }
                    kt.gf8_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), gp.empty() ? nullptr : gp.data(), len, acc);
                    ref_kt.gf8_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), wp.empty() ? nullptr : wp.data(), len, acc);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (gv[r] != wv[r] || !check_canaries(gv[r], off, len, "gf8_mul_add_batch")) {
                            std::fprintf(stderr, "FAIL [%s]: gf8_mul_add_batch %zux%zu len=%zu acc=%d row=%zu\n",
                                         isa_name(kt.isa), sh.rows, sh.cols, len, acc ? 1 : 0, r);
                            return false;
                        }
                    }
                }
            }
        }
    }

    /* 10. gf16_lincomb & gf16_mul_add_batch (pure-GF8 fast path, 16KiB row1 strip, cols>64 chunking, odd trailing byte untouched). */
    {
        const std::size_t lc16_counts[] = {0u, 1u, 2u, 3u, 4u, 5u, 9u, 33u, 67u};
        const std::size_t lc16_lens[]   = {0u, 1u, 2u, 3u, 14u, 16u, 18u, 30u, 32u, 34u, 62u, 64u, 66u, 126u, 128u, 129u, 130u, 256u, 258u, 4096u, 4100u, 16514u};
        for (const std::size_t cnt : lc16_counts) {
            for (const std::size_t len : lc16_lens) {
                if (cnt >= 33u && len != 0u && len != 3u && len != 129u && len != 258u && len != 4100u && len != 16514u) continue;
                if (cnt < 33u && len == 16514u && cnt != 5u && cnt != 9u) continue;
                const std::size_t even_len = len & ~std::size_t(1u);
                const std::size_t off      = kGuard + ((cnt + len) % 5u);
                const std::size_t total    = off + len + kGuard;
                std::vector<std::vector<uint8_t>> sv(cnt, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> sp(cnt, nullptr);
                std::vector<uint16_t> cf(cnt, 0u);
                for (std::size_t k = 0u; k < cnt; ++k) {
                    fill_rand(sv[k].data() + off, len, rng);
                    sp[k] = sv[k].data() + off;
                    cf[k] = static_cast<uint16_t>(splitmix64(rng) & 0xFFFFu);
                }
                for (unsigned mode = 0u; mode < 2u; ++mode) {
                    std::vector<uint16_t> mcf = cf;
                    std::vector<const uint8_t*> msp = sp;
                    if (mode == 0u && cnt >= 4u) {
                        mcf[0] = 0u; msp[0] = nullptr;
                        mcf[1] = 1u;
                        mcf[2] = 0x0053u;
                    } else if (mode == 1u) {
                        for (std::size_t k = 0u; k < cnt; ++k) {
                            mcf[k] = static_cast<uint16_t>(mcf[k] & 0x00FFu);
                            if (mcf[k] == 0u) msp[k] = nullptr;
                        }
                    } else {
                        for (std::size_t k = 0u; k < cnt; ++k) {
                            if (mcf[k] == 0u) msp[k] = nullptr;
                        }
                    }
                    for (const bool acc : {false, true}) {
                        std::vector<uint8_t> got(total, kCanary), want(total, kCanary);
                        fill_rand(got.data() + off, even_len, rng);
                        want = got;
                        kt.gf16_lincomb(got.data() + off, msp.empty() ? nullptr : msp.data(), mcf.empty() ? nullptr : mcf.data(), cnt, len, acc);
                        ref_kt.gf16_lincomb(want.data() + off, msp.empty() ? nullptr : msp.data(), mcf.empty() ? nullptr : mcf.data(), cnt, len, acc);
                        if (got != want || !check_canaries(got, off, even_len, "gf16_lincomb")) {
                            std::fprintf(stderr, "FAIL [%s]: gf16_lincomb cnt=%zu len=%zu mode=%u acc=%d\n",
                                         isa_name(kt.isa), cnt, len, mode, acc ? 1 : 0);
                            return false;
                        }
                    }
                }
            }
        }

        const Shape b16_shapes[] = {
            {0u, 4u}, {4u, 0u}, {1u, 1u}, {1u, 5u}, {2u, 1u}, {2u, 5u},
            {3u, 6u}, {4u, 1u}, {4u, 5u}, {4u, 67u}, {5u, 9u}, {6u, 7u}, {7u, 5u}
        };
        const std::size_t b16_lens[] = {0u, 1u, 2u, 3u, 15u, 16u, 32u, 64u, 126u, 128u, 129u, 130u, 256u, 258u, 2048u, 2178u, 4096u, 4226u};
        for (const Shape sh : b16_shapes) {
            std::vector<uint16_t> mat(sh.rows * sh.cols);
            for (std::size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<uint16_t>(splitmix64(rng) & 0xFFFFu);
            if (sh.cols >= 5u && sh.rows >= 2u) {
                for (std::size_t r = 0u; r < sh.rows; ++r) mat[r * sh.cols + 2u] = 0u;
            }
            if (sh.rows >= 5u && sh.cols >= 2u) {
                for (std::size_t c = 0u; c < sh.cols; ++c) mat[4u * sh.cols + c] = 0u;
            }
            for (const std::size_t len : b16_lens) {
                if (sh.cols >= 32u && len != 0u && len != 3u && len != 129u && len != 258u && len != 4226u) continue;
                const std::size_t even_len = len & ~std::size_t(1u);
                const std::size_t off      = kGuard + ((sh.rows + len) % 5u);
                const std::size_t total    = off + len + kGuard;
                std::vector<std::vector<uint8_t>> iv(sh.cols, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> ip(sh.cols, nullptr);
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    bool col_nz = false;
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (mat[r * sh.cols + c] != 0u) { col_nz = true; break; }
                    }
                    if (col_nz) {
                        fill_rand(iv[c].data() + off, len, rng);
                        ip[c] = iv[c].data() + off;
                    }
                }
                for (const bool acc : {false, true}) {
                    std::vector<std::vector<uint8_t>> gv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<std::vector<uint8_t>> wv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<uint8_t*> gp(sh.rows), wp(sh.rows);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        fill_rand(gv[r].data() + off, even_len, rng);
                        wv[r] = gv[r];
                        gp[r] = gv[r].data() + off;
                        wp[r] = wv[r].data() + off;
                    }
                    kt.gf16_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), gp.empty() ? nullptr : gp.data(), len, acc);
                    ref_kt.gf16_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), wp.empty() ? nullptr : wp.data(), len, acc);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (gv[r] != wv[r] || !check_canaries(gv[r], off, even_len, "gf16_mul_add_batch")) {
                            std::fprintf(stderr, "FAIL [%s]: gf16_mul_add_batch %zux%zu len=%zu acc=%d row=%zu\n",
                                         isa_name(kt.isa), sh.rows, sh.cols, len, acc ? 1 : 0, r);
                            return false;
                        }
                    }
                }
            }
        }
    }

    /* 11. GF(2^32) field axioms + gf32_lincomb, gf32_mul_add_batch & gf32_split_matvec (packed <-> split equivalence!). */
    {
        const uint32_t elems[8] = {
            0x00000000u, 0x00000001u, 0x00010000u, 0x00012000u,
            0x203A0108u, 0xF4140051u, 0xDEADBEEFu, 0xA55A1234u
        };
        if (ref_gf32_mul(0x00010000u, 0x00010000u) != 0x00012000u) {
            std::fprintf(stderr, "FAIL [%s]: GF(2^32) v^2 != v + 0x2000\n", isa_name(kt.isa));
            return false;
        }
        for (const std::size_t n_el : {std::size_t(4u), std::size_t(64u), std::size_t(71u)}) {
            const std::size_t bytes = n_el * 4u;
            std::vector<uint8_t> in_a(bytes), in_b(bytes), out_g(bytes), out_ab(bytes), out_ba(bytes);
            for (std::size_t i = 0u; i < n_el; ++i) {
                const uint32_t va = (i < 8u) ? elems[i] : static_cast<uint32_t>(splitmix64(rng));
                const uint32_t vb = (i < 8u) ? elems[(i * 3u + 1u) & 7u] : static_cast<uint32_t>(splitmix64(rng));
                in_a[i * 4u + 0u] = static_cast<uint8_t>(va & 0xFFu);
                in_a[i * 4u + 1u] = static_cast<uint8_t>((va >> 8u) & 0xFFu);
                in_a[i * 4u + 2u] = static_cast<uint8_t>((va >> 16u) & 0xFFu);
                in_a[i * 4u + 3u] = static_cast<uint8_t>((va >> 24u) & 0xFFu);
                in_b[i * 4u + 0u] = static_cast<uint8_t>(vb & 0xFFu);
                in_b[i * 4u + 1u] = static_cast<uint8_t>((vb >> 8u) & 0xFFu);
                in_b[i * 4u + 2u] = static_cast<uint8_t>((vb >> 16u) & 0xFFu);
                in_b[i * 4u + 3u] = static_cast<uint8_t>((vb >> 24u) & 0xFFu);
            }
            const uint32_t ca = 0xDEADBEEFu, cb = 0x203A0108u, cc = 0xF4140051u;
            const uint8_t* sa[1] = {in_a.data()};
            kt.gf32_lincomb(out_g.data(), sa, &ca, 1u, bytes, false);
            for (std::size_t i = 0u; i < n_el; ++i) {
                const uint32_t va =
                    static_cast<uint32_t>(in_a[i * 4u + 0u]) |
                    (static_cast<uint32_t>(in_a[i * 4u + 1u]) << 8u) |
                    (static_cast<uint32_t>(in_a[i * 4u + 2u]) << 16u) |
                    (static_cast<uint32_t>(in_a[i * 4u + 3u]) << 24u);
                const uint32_t got =
                    static_cast<uint32_t>(out_g[i * 4u + 0u]) |
                    (static_cast<uint32_t>(out_g[i * 4u + 1u]) << 8u) |
                    (static_cast<uint32_t>(out_g[i * 4u + 2u]) << 16u) |
                    (static_cast<uint32_t>(out_g[i * 4u + 3u]) << 24u);
                if (got != ref_gf32_mul(ca, va)) {
                    std::fprintf(stderr, "FAIL [%s]: gf32_lincomb vs ref_gf32_mul n_el=%zu i=%zu\n", isa_name(kt.isa), n_el, i);
                    return false;
                }
            }
            const uint8_t* sg[1] = {out_g.data()};
            const uint32_t cab = ref_gf32_mul(cb, ca);
            kt.gf32_lincomb(out_ab.data(), sg, &cb, 1u, bytes, false);
            kt.gf32_lincomb(out_ba.data(), sa, &cab, 1u, bytes, false);
            if (out_ab != out_ba) {
                std::fprintf(stderr, "FAIL [%s]: GF(2^32) associativity failed\n", isa_name(kt.isa));
                return false;
            }
            std::vector<uint8_t> ab_xor(bytes), lhs(bytes), rhs(bytes);
            for (std::size_t i = 0u; i < bytes; ++i) ab_xor[i] = static_cast<uint8_t>(in_a[i] ^ in_b[i]);
            const uint8_t* sab[1] = {ab_xor.data()};
            const uint8_t* s2[2]  = {in_a.data(), in_b.data()};
            const uint32_t c2[2]  = {cc, cc};
            kt.gf32_lincomb(lhs.data(), sab, &cc, 1u, bytes, false);
            kt.gf32_lincomb(rhs.data(), s2, c2, 2u, bytes, false);
            if (lhs != rhs) {
                std::fprintf(stderr, "FAIL [%s]: GF(2^32) distributivity failed\n", isa_name(kt.isa));
                return false;
            }
        }

        const Shape b32_shapes[] = {
            {0u, 4u}, {4u, 0u}, {1u, 1u}, {1u, 2u}, {1u, 3u}, {1u, 7u},
            {2u, 1u}, {2u, 5u}, {3u, 4u}, {4u, 5u}, {5u, 6u}, {7u, 5u}, {8u, 7u}, {9u, 5u}
        };
        const std::size_t b32_lens[] = {
            0u, 1u, 2u, 3u, 4u, 5u, 7u, 16u, 63u, 64u, 68u, 127u, 128u, 131u,
            252u, 255u, 256u, 257u, 260u, 512u, 4096u, 4099u, 4356u, 16644u
        };
        for (const Shape sh : b32_shapes) {
            std::vector<uint32_t> mat(sh.rows * sh.cols);
            for (std::size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<uint32_t>(splitmix64(rng));
            if (sh.cols >= 4u && sh.rows >= 2u) {
                for (std::size_t r = 0u; r < sh.rows; ++r) mat[r * sh.cols + 1u] = 0u;
            }
            if (sh.rows >= 4u && sh.cols >= 3u) {
                mat[0u * sh.cols + 0u] = 0u; mat[1u * sh.cols + 0u] = 0u;
                for (std::size_t c = 0u; c < sh.cols; ++c) mat[2u * sh.cols + c] = 0u;
                if (sh.rows >= 8u) {
                    for (std::size_t c = 0u; c < sh.cols; ++c) {
                        mat[4u * sh.cols + c] = 0u;
                        mat[5u * sh.cols + c] = 0u;
                    }
                }
            }
            for (const std::size_t len : b32_lens) {
                if (len == 16644u && sh.rows != 1u && sh.rows != 9u) continue;
                if (sh.rows >= 7u && (len == 1u || len == 2u || len == 5u || len == 16u || len == 63u || len == 68u || len == 127u || len == 131u || len == 252u || len == 255u || len == 257u)) continue;
                const std::size_t mul4  = len & ~std::size_t(3u);
                const std::size_t off   = kGuard + ((sh.rows + len) % 5u);
                const std::size_t total = off + len + kGuard;
                std::vector<std::vector<uint8_t>> iv(sh.cols, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> ip(sh.cols, nullptr);
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    bool col_nz = false;
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (mat[r * sh.cols + c] != 0u) { col_nz = true; break; }
                    }
                    if (col_nz) {
                        fill_rand(iv[c].data() + off, len, rng);
                        ip[c] = iv[c].data() + off;
                    }
                }
                for (const bool acc : {false, true}) {
                    std::vector<std::vector<uint8_t>> gv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<std::vector<uint8_t>> wv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<uint8_t*> gp(sh.rows), wp(sh.rows);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        fill_rand(gv[r].data() + off, mul4, rng);
                        wv[r] = gv[r];
                        gp[r] = gv[r].data() + off;
                        wp[r] = wv[r].data() + off;
                    }
                    kt.gf32_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), gp.empty() ? nullptr : gp.data(), len, acc);
                    ref_kt.gf32_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), wp.empty() ? nullptr : wp.data(), len, acc);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (gv[r] != wv[r] || !check_canaries(gv[r], off, mul4, "gf32_mul_add_batch")) {
                            std::fprintf(stderr, "FAIL [%s]: gf32_mul_add_batch %zux%zu len=%zu acc=%d row=%zu\n",
                                         isa_name(kt.isa), sh.rows, sh.cols, len, acc ? 1 : 0, r);
                            return false;
                        }
                    }
                    if (sh.rows == 1u) {
                        std::vector<uint8_t> lg(total, kCanary), lw(total, kCanary);
                        fill_rand(lg.data() + off, mul4, rng);
                        lw = lg;
                        kt.gf32_lincomb(lg.data() + off, ip.empty() ? nullptr : ip.data(), mat.data(), sh.cols, len, acc);
                        ref_kt.gf32_lincomb(lw.data() + off, ip.empty() ? nullptr : ip.data(), mat.data(), sh.cols, len, acc);
                        if (lg != lw || !check_canaries(lg, off, mul4, "gf32_lincomb")) {
                            std::fprintf(stderr, "FAIL [%s]: gf32_lincomb cols=%zu len=%zu acc=%d\n",
                                         isa_name(kt.isa), sh.cols, len, acc ? 1 : 0);
                            return false;
                        }
                    }
                }
            }
        }

        /* Direct gf32_lincomb edge-case sweep: src_count == 0, all-zero nullptr
         * srcs, mixed sparse nullptr + explicit coeff == 1u, and odd-mod-4 byte
         * lengths in both accumulate modes. */
        const std::size_t lc32_edge_lens[] = {
            0u, 1u, 2u, 3u, 4u, 6u, 66u, 256u, 258u, 4100u
        };
        for (const std::size_t len : lc32_edge_lens) {
            const std::size_t mul4  = len & ~std::size_t(3u);
            const std::size_t off   = kGuard + (len % 5u);
            const std::size_t total = off + len + kGuard;
            std::vector<uint8_t> s1(total, kCanary), s3(total, kCanary);
            fill_rand(s1.data() + off, len, rng);
            fill_rand(s3.data() + off, len, rng);

            const uint8_t* srcs_zero[4]  = {nullptr, nullptr, nullptr, nullptr};
            const uint32_t coef_zero[4]  = {0u, 0u, 0u, 0u};
            const uint8_t* srcs_mix[4]   = {nullptr, s1.data() + off, nullptr, s3.data() + off};
            const uint32_t coef_one1[4]  = {0u, 1u, 0u, 0x203A0108u};
            const uint32_t coef_one2[4]  = {0u, 0xF4140051u, 0u, 1u};

            for (const bool acc : {false, true}) {
                for (int kind = 0; kind < 4; ++kind) {
                    std::vector<uint8_t> lg(total, kCanary), lw(total, kCanary);
                    fill_rand(lg.data() + off, mul4, rng);
                    lw = lg;
                    if (kind == 0) {
                        kt.gf32_lincomb(lg.data() + off, nullptr, nullptr, 0u, len, acc);
                        ref_kt.gf32_lincomb(lw.data() + off, nullptr, nullptr, 0u, len, acc);
                    } else if (kind == 1) {
                        kt.gf32_lincomb(lg.data() + off, srcs_zero, coef_zero, 4u, len, acc);
                        ref_kt.gf32_lincomb(lw.data() + off, srcs_zero, coef_zero, 4u, len, acc);
                    } else if (kind == 2) {
                        kt.gf32_lincomb(lg.data() + off, srcs_mix, coef_one1, 4u, len, acc);
                        ref_kt.gf32_lincomb(lw.data() + off, srcs_mix, coef_one1, 4u, len, acc);
                    } else {
                        kt.gf32_lincomb(lg.data() + off, srcs_mix, coef_one2, 4u, len, acc);
                        ref_kt.gf32_lincomb(lw.data() + off, srcs_mix, coef_one2, 4u, len, acc);
                    }
                    if (lg != lw || !check_canaries(lg, off, mul4, "gf32_lincomb_edge")) {
                        std::fprintf(stderr, "FAIL [%s]: gf32_lincomb edge kind=%d len=%zu acc=%d\n",
                                     isa_name(kt.isa), kind, len, acc ? 1 : 0);
                        return false;
                    }
                }
            }
        }

        struct SplitGeom { std::size_t plane_bytes; std::size_t num_blocks; };
        const SplitGeom split_geoms[] = {
            {0u, 3u}, {256u, 0u}, {1u, 2u}, {2u, 3u}, {3u, 2u}, {16u, 3u}, {64u, 2u},
            {126u, 2u}, {128u, 1u}, {128u, 5u}, {129u, 2u}, {130u, 2u},
            {256u, 1u}, {256u, 3u}, {256u, 8u}, {256u, 9u}, {256u, 33u},
            {258u, 2u}, {512u, 5u}, {2048u, 2u}, {2050u, 2u}, {2178u, 1u}
        };
        const Shape sp32_shapes[] = {
            {0u, 4u}, {4u, 0u}, {1u, 1u}, {1u, 3u}, {1u, 5u}, {2u, 4u},
            {3u, 5u}, {4u, 4u}, {5u, 5u}, {7u, 4u}, {8u, 6u}, {9u, 4u}
        };
        for (const Shape sh : sp32_shapes) {
            std::vector<uint32_t> mat(sh.rows * sh.cols);
            for (std::size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<uint32_t>(splitmix64(rng));
            if (sh.cols >= 4u && sh.rows >= 2u) {
                for (std::size_t r = 0u; r < sh.rows; ++r) mat[r * sh.cols + 2u] = 0u;
            }
            if (sh.rows >= 8u && sh.cols >= 3u) {
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    mat[2u * sh.cols + c] = 0u;
                    mat[3u * sh.cols + c] = 0u;
                }
            }
            for (const SplitGeom sg : split_geoms) {
                if (sg.num_blocks >= 33u && sh.rows != 1u && sh.rows != 8u && sh.rows != 9u) continue;
                if (sg.plane_bytes >= 2048u && sh.rows != 1u && sh.rows != 2u && sh.rows != 5u && sh.rows != 8u) continue;
                if (sh.rows >= 7u && (sg.plane_bytes == 1u || sg.plane_bytes == 2u || sg.plane_bytes == 16u || sg.plane_bytes == 64u || sg.plane_bytes == 126u || sg.plane_bytes == 128u)) continue;
                const std::size_t stride = sg.plane_bytes * 2u;
                const std::size_t span   = stride * sg.num_blocks;
                const std::size_t off    = kGuard + ((sh.rows + sg.plane_bytes + sg.num_blocks) % 5u);
                const std::size_t total  = off + span + kGuard;
                std::vector<std::vector<uint8_t>> iv(sh.cols, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> ip(sh.cols, nullptr);
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    bool col_nz = false;
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (mat[r * sh.cols + c] != 0u) { col_nz = true; break; }
                    }
                    if (col_nz) {
                        fill_rand(iv[c].data() + off, span, rng);
                        ip[c] = iv[c].data() + off;
                    }
                }
                for (const bool acc : {false, true}) {
                    std::vector<std::vector<uint8_t>> gv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<std::vector<uint8_t>> wv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<uint8_t*> gp(sh.rows), wp(sh.rows);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        const std::size_t half_n = sg.plane_bytes & ~std::size_t(1u);
                        for (std::size_t b = 0u; b < sg.num_blocks; ++b) {
                            fill_rand(gv[r].data() + off + b * stride, half_n, rng);
                            fill_rand(gv[r].data() + off + b * stride + sg.plane_bytes, half_n, rng);
                        }
                        wv[r] = gv[r];
                        gp[r] = gv[r].data() + off;
                        wp[r] = wv[r].data() + off;
                    }
                    kt.gf32_split_matvec(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), gp.empty() ? nullptr : gp.data(), sg.plane_bytes, sg.num_blocks, acc);
                    ref_kt.gf32_split_matvec(mat.data(), sh.rows, sh.cols, ip.empty() ? nullptr : ip.data(), wp.empty() ? nullptr : wp.data(), sg.plane_bytes, sg.num_blocks, acc);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (gv[r] != wv[r] || !check_canaries(gv[r], off, span, "gf32_split_matvec")) {
                            std::fprintf(stderr, "FAIL [%s]: gf32_split_matvec %zux%zu plane=%zu blks=%zu acc=%d row=%zu\n",
                                         isa_name(kt.isa), sh.rows, sh.cols, sg.plane_bytes, sg.num_blocks, acc ? 1 : 0, r);
                            return false;
                        }
                        if ((sg.plane_bytes & 1u) != 0u) {
                            for (std::size_t b = 0u; b < sg.num_blocks; ++b) {
                                const std::size_t bbase = off + b * stride;
                                if (gv[r][bbase + sg.plane_bytes - 1u] != kCanary ||
                                    gv[r][bbase + 2u * sg.plane_bytes - 1u] != kCanary) {
                                    std::fprintf(stderr, "FAIL [%s]: gf32_split_matvec clobbered odd plane byte\n", isa_name(kt.isa));
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
        }

        /* 11d. Direct mathematical equivalence between gf32_split_matvec and gf32_mul_add_batch! */
        {
            const std::size_t rows = 5u, cols = 6u, plane_b = 256u, nblks = 9u;
            const std::size_t total_b = plane_b * 2u * nblks;
            std::vector<uint32_t> mat(rows * cols);
            for (std::size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<uint32_t>(splitmix64(rng));
            std::vector<std::vector<uint8_t>> p_in(cols, std::vector<uint8_t>(total_b));
            std::vector<std::vector<uint8_t>> s_in(cols, std::vector<uint8_t>(total_b));
            std::vector<const uint8_t*> pip(cols), sip(cols);
            for (std::size_t c = 0u; c < cols; ++c) {
                fill_rand(p_in[c].data(), total_b, rng);
                for (std::size_t b = 0u; b < nblks; ++b) {
                    const std::size_t boff = b * plane_b * 2u;
                    for (std::size_t e = 0u; e < plane_b / 2u; ++e) {
                        s_in[c][boff + e * 2u]                = p_in[c][boff + e * 4u];
                        s_in[c][boff + e * 2u + 1u]           = p_in[c][boff + e * 4u + 1u];
                        s_in[c][boff + plane_b + e * 2u]      = p_in[c][boff + e * 4u + 2u];
                        s_in[c][boff + plane_b + e * 2u + 1u] = p_in[c][boff + e * 4u + 3u];
                    }
                }
                pip[c] = p_in[c].data();
                sip[c] = s_in[c].data();
            }
            std::vector<std::vector<uint8_t>> p_out(rows, std::vector<uint8_t>(total_b, 0u));
            std::vector<std::vector<uint8_t>> s_out(rows, std::vector<uint8_t>(total_b, 0u));
            std::vector<uint8_t*> pop(rows), sop(rows);
            for (std::size_t r = 0u; r < rows; ++r) { pop[r] = p_out[r].data(); sop[r] = s_out[r].data(); }
            kt.gf32_mul_add_batch(mat.data(), rows, cols, pip.data(), pop.data(), total_b, false);
            kt.gf32_split_matvec(mat.data(), rows, cols, sip.data(), sop.data(), plane_b, nblks, false);
            for (std::size_t r = 0u; r < rows; ++r) {
                for (std::size_t b = 0u; b < nblks; ++b) {
                    const std::size_t boff = b * plane_b * 2u;
                    for (std::size_t e = 0u; e < plane_b / 2u; ++e) {
                        if (s_out[r][boff + e * 2u]                != p_out[r][boff + e * 4u] ||
                            s_out[r][boff + e * 2u + 1u]           != p_out[r][boff + e * 4u + 1u] ||
                            s_out[r][boff + plane_b + e * 2u]      != p_out[r][boff + e * 4u + 2u] ||
                            s_out[r][boff + plane_b + e * 2u + 1u] != p_out[r][boff + e * 4u + 3u]) {
                            std::fprintf(stderr, "FAIL [%s]: gf32 split vs packed equivalence mismatch r=%zu b=%zu e=%zu\n",
                                         isa_name(kt.isa), r, b, e);
                            return false;
                        }
                    }
                }
            }
        }
    }

    /* 11b. e16_mul_gamma_aos, e16_mul_gamma_inv_aos, e16_mul_z_inv_aos, t16_cauchy145, dft15_pfa differential tests. */
    {
        const std::size_t e16_stripes[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 63u, 64u, 65u, 129u};
        for (const std::size_t ns : e16_stripes) {
            const std::size_t nb  = ns * 16u;
            const std::size_t off = kGuard + (ns % 7u);
            const std::size_t tot = off + nb + kGuard;
            std::vector<uint8_t> src(tot, kCanary);
            fill_rand(src.data() + off, nb, rng);
            for (int op = 0; op < 3; ++op) {
                std::vector<uint8_t> got(tot, kCanary), want(tot, kCanary), inp(src);
                auto fn_g = (op == 0) ? kt.e16_mul_gamma_aos : ((op == 1) ? kt.e16_mul_gamma_inv_aos : kt.e16_mul_z_inv_aos);
                auto fn_w = (op == 0) ? ref_kt.e16_mul_gamma_aos : ((op == 1) ? ref_kt.e16_mul_gamma_inv_aos : ref_kt.e16_mul_z_inv_aos);
                fn_g(src.data() + off, got.data() + off, nb);
                fn_w(src.data() + off, want.data() + off, nb);
                if (got != want || !check_canaries(got, off, nb, "e16_aos_op")) {
                    std::fprintf(stderr, "FAIL [%s]: e16_aos op=%d mismatch ns=%zu\n", isa_name(kt.isa), op, ns);
                    return false;
                }
                fn_g(inp.data() + off, inp.data() + off, nb);
                if (inp != want || !check_canaries(inp, off, nb, "e16_aos_inplace")) {
                    std::fprintf(stderr, "FAIL [%s]: e16_aos inplace op=%d mismatch ns=%zu\n", isa_name(kt.isa), op, ns);
                    return false;
                }
            }
            std::vector<uint8_t> tmp(tot, kCanary), rt(tot, kCanary);
            kt.e16_mul_gamma_aos(src.data() + off, tmp.data() + off, nb);
            kt.e16_mul_gamma_inv_aos(tmp.data() + off, rt.data() + off, nb);
            if (rt != src) {
                std::fprintf(stderr, "FAIL [%s]: e16 gamma roundtrip mismatch ns=%zu\n", isa_name(kt.isa), ns);
                return false;
            }
        }
        if (kt.isa != LYNX_ISA_SCALAR) {
            if (kt.t16_cauchy145 == nullptr || kt.dft15_pfa == nullptr) {
                std::fprintf(stderr, "FAIL [%s]: t16_cauchy145 or dft15_pfa is null on SIMD tier\n", isa_name(kt.isa));
                return false;
            }
            const lynx_internal::KernelTable* simd_ref = lynx_internal::kernel_table_for_isa(LYNX_ISA_SSSE3);
            if (simd_ref == nullptr) simd_ref = &kt;
            const std::size_t lens[] = {0u, 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 255u, 256u, 257u, 577u};
            for (const std::size_t len : lens) {
                std::vector<std::vector<uint8_t>> d_in(15u, std::vector<uint8_t>(len + 16u, 0u));
                std::vector<std::vector<uint8_t>> d_g(15u, std::vector<uint8_t>(len + 16u, kCanary));
                std::vector<std::vector<uint8_t>> d_w(15u, std::vector<uint8_t>(len + 16u, kCanary));
                std::vector<std::vector<uint8_t>> d_rt(15u, std::vector<uint8_t>(len + 16u, 0u));
                const uint8_t* ip[15]{}; uint8_t* gp[15]{}; uint8_t* wp[15]{}; const uint8_t* gcp[15]{}; uint8_t* rtp[15]{};
                for (std::size_t i = 0u; i < 15u; ++i) {
                    fill_rand(d_in[i].data(), len, rng);
                    ip[i] = d_in[i].data(); gp[i] = d_g[i].data(); wp[i] = d_w[i].data();
                    gcp[i] = d_g[i].data(); rtp[i] = d_rt[i].data();
                }
                kt.dft15_pfa(false, ip, gp, len);
                simd_ref->dft15_pfa(false, ip, wp, len);
                if (d_g != d_w) {
                    std::fprintf(stderr, "FAIL [%s]: dft15_pfa fwd mismatch len=%zu\n", isa_name(kt.isa), len);
                    return false;
                }
                kt.dft15_pfa(true, gcp, rtp, len);
                for (std::size_t i = 0u; i < 15u; ++i) {
                    if (std::memcmp(d_rt[i].data(), d_in[i].data(), len) != 0) {
                        std::fprintf(stderr, "FAIL [%s]: dft15_pfa inv roundtrip mismatch len=%zu i=%zu\n", isa_name(kt.isa), len, i);
                        return false;
                    }
                }
                std::vector<std::vector<uint8_t>> c_in(64u, std::vector<uint8_t>(len + 16u, 0u));
                const uint8_t* cin_p[64]{};
                for (std::size_t i = 0u; i < 64u; ++i) {
                    fill_rand(c_in[i].data(), len, rng);
                    cin_p[i] = ((i % 7u) == 3u) ? nullptr : c_in[i].data();
                }
                for (int mode = 0; mode < 3; ++mode) {
                    const bool want_dx = (mode == 1), xor_dy = (mode == 2);
                    std::vector<std::vector<uint8_t>> yg(16u, std::vector<uint8_t>(len + 16u, kCanary));
                    std::vector<std::vector<uint8_t>> yw(16u, std::vector<uint8_t>(len + 16u, kCanary));
                    std::vector<std::vector<uint8_t>> dxg(16u, std::vector<uint8_t>(len + 16u, kCanary));
                    std::vector<std::vector<uint8_t>> dxw(16u, std::vector<uint8_t>(len + 16u, kCanary));
                    uint8_t* ygp[16]{}; uint8_t* ywp[16]{}; uint8_t* dxgp[16]{}; uint8_t* dxwp[16]{};
                    for (std::size_t u = 0u; u < 16u; ++u) {
                        ygp[u] = yg[u].data(); ywp[u] = yw[u].data();
                        dxgp[u] = dxg[u].data(); dxwp[u] = dxw[u].data();
                    }
                    kt.t16_cauchy145(cin_p, ygp, want_dx ? dxgp : nullptr, xor_dy, len);
                    simd_ref->t16_cauchy145(cin_p, ywp, want_dx ? dxwp : nullptr, xor_dy, len);
                    if (yg != yw || (want_dx && dxg != dxw)) {
                        std::fprintf(stderr, "FAIL [%s]: t16_cauchy145 mode=%d mismatch len=%zu\n", isa_name(kt.isa), mode, len);
                        return false;
                    }
                }
            }
        }
    }

    /* 12. aos16_to_soa16 & soa16_to_aos16 differential tests + exact roundtrip + canaries. */
    {
        const std::size_t stripes[] = {0u, 1u, 2u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u, 127u, 128u, 131u, 513u};
        for (const std::size_t ns : stripes) {
            const std::size_t off_a  = kGuard + (ns % 7u);
            const std::size_t aos_b  = ns * 16u;
            const std::size_t tot_a  = off_a + aos_b + kGuard;
            std::vector<uint8_t> src_aos(tot_a, kCanary);
            fill_rand(src_aos.data() + off_a, aos_b, rng);

            std::vector<std::vector<uint8_t>> got_lanes(16u), want_lanes(16u);
            uint8_t* gl_p[16]{};
            uint8_t* wl_p[16]{};
            const uint8_t* gl_cp[16]{};
            std::size_t lane_offs[16]{};
            for (std::size_t l = 0u; l < 16u; ++l) {
                lane_offs[l] = kGuard + ((ns + l) % 5u);
                const std::size_t tot_l = lane_offs[l] + ns + kGuard;
                got_lanes[l].assign(tot_l, kCanary);
                want_lanes[l].assign(tot_l, kCanary);
                gl_p[l]  = got_lanes[l].data() + lane_offs[l];
                wl_p[l]  = want_lanes[l].data() + lane_offs[l];
                gl_cp[l] = gl_p[l];
            }

            kt.aos16_to_soa16(src_aos.data() + off_a, gl_p, ns);
            ref_kt.aos16_to_soa16(src_aos.data() + off_a, wl_p, ns);
            for (std::size_t l = 0u; l < 16u; ++l) {
                if (got_lanes[l] != want_lanes[l] || !check_canaries(got_lanes[l], lane_offs[l], ns, "aos16_to_soa16")) {
                    std::fprintf(stderr, "FAIL [%s]: aos16_to_soa16 ns=%zu lane=%zu\n", isa_name(kt.isa), ns, l);
                    return false;
                }
            }

            std::vector<uint8_t> rt_got(tot_a, kCanary), rt_want(tot_a, kCanary);
            kt.soa16_to_aos16(gl_cp, rt_got.data() + off_a, ns);
            ref_kt.soa16_to_aos16(gl_cp, rt_want.data() + off_a, ns);
            if (rt_got != rt_want || rt_got != src_aos || !check_canaries(rt_got, off_a, aos_b, "soa16_to_aos16")) {
                std::fprintf(stderr, "FAIL [%s]: soa16_to_aos16 roundtrip ns=%zu\n", isa_name(kt.isa), ns);
                return false;
            }
        }
    }

    /* 13. Cycle-2 regression coverage:
     *   13a. gf32_split_matvec small-plane coalescing (16..128B planes, 1..64 blocks, rows=1..9)
     *        + direct equivalence vs gf32_mul_add_batch on 16B/32B/64B planes.
     *   13b. xor_multi_region 4 KiB strip boundaries & 2..17-way + multi-strip self-alias (cnt==1).
     *   13c. gf8_lincomb mixed {0, 1, >1} split thresholds & multi-strip boundaries (>4 KiB).
     *   13d. gf16_lincomb & gf16_mul_add_batch 4 KiB strip boundaries, mixed coeffs & odd tails. */
    {
        /* 13a. gf32_split_matvec small-plane sweep (incl. 1007 32Bx64 & 1008 16Bx64 + full+tail chunk geometries) */
        const std::size_t sp_planes[] = {16u, 32u, 33u, 48u, 64u, 80u, 96u, 112u, 128u};
        const Shape sp_c2_shapes[]    = {
            {1u, 1u}, {1u, 8u}, {2u, 5u}, {3u, 7u}, {4u, 8u},
            {5u, 11u}, {7u, 6u}, {8u, 9u}, {9u, 5u}
        };
        for (const Shape sh : sp_c2_shapes) {
            std::vector<uint32_t> mat(sh.rows * sh.cols);
            for (std::size_t i = 0u; i < mat.size(); ++i) {
                mat[i] = static_cast<uint32_t>(splitmix64(rng));
            }
            if (sh.cols >= 5u) {
                for (std::size_t r = 0u; r < sh.rows; ++r) {
                    mat[r * sh.cols + 2u] = 0u; /* sparse zero column -> nullptr */
                }
                mat[0u] = 0x00000001u;
                mat[1u] = 0x00010000u;
                mat[3u] = 0x00000053u;
            }
            if (sh.rows >= 5u && sh.cols >= 2u) {
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    mat[3u * sh.cols + c] = 0u; /* all-zero row */
                }
            }
            if (sh.rows >= 7u && sh.cols >= 2u) {
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    mat[2u * sh.cols + c] = 0u;               /* all-zero row-pair (2, 3) */
                    mat[(sh.rows - 1u) * sh.cols + c] = 0u;   /* all-zero trailing odd row */
                }
            }
            const std::size_t sp_blks_ext[] = {1u, 2u, 3u, 5u, 8u, 9u, 17u, 33u, 64u, 65u, 129u};
            for (const std::size_t pb : sp_planes) {
                for (const std::size_t nb : sp_blks_ext) {
                    if (nb == 33u  && (pb != 64u || (sh.rows != 4u && sh.rows != 9u))) continue;
                    if (nb == 64u  && pb != 16u && pb != 32u && pb != 64u) continue;
                    if (nb == 64u  && sh.rows != 4u && sh.rows != 8u && sh.rows != 9u) continue;
                    if (nb == 65u  && (pb != 32u || (sh.rows != 4u && sh.rows != 9u))) continue;
                    if (nb == 129u && (pb != 16u || (sh.rows != 4u && sh.rows != 9u))) continue;
                    if (nb == 17u  && pb > 64u && sh.rows >= 7u) continue;
                    const std::size_t stride = pb * 2u;
                    const std::size_t span   = stride * nb;
                    const std::size_t off    = kGuard + ((sh.rows + pb + nb) % 7u);
                    const std::size_t total  = off + span + kGuard;
                    std::vector<std::vector<uint8_t>> iv(sh.cols, std::vector<uint8_t>(total, kCanary));
                    std::vector<const uint8_t*> ip(sh.cols, nullptr);
                    for (std::size_t c = 0u; c < sh.cols; ++c) {
                        bool col_nz = false;
                        for (std::size_t r = 0u; r < sh.rows; ++r) {
                            if (mat[r * sh.cols + c] != 0u) { col_nz = true; break; }
                        }
                        if (col_nz) {
                            fill_rand(iv[c].data() + off, span, rng);
                            ip[c] = iv[c].data() + off;
                        }
                    }
                    for (const bool acc : {false, true}) {
                        std::vector<std::vector<uint8_t>> gv(sh.rows, std::vector<uint8_t>(total, kCanary));
                        std::vector<std::vector<uint8_t>> wv(sh.rows, std::vector<uint8_t>(total, kCanary));
                        std::vector<uint8_t*> gp(sh.rows), wp(sh.rows);
                        const std::size_t half_n = pb & ~std::size_t(1u);
                        for (std::size_t r = 0u; r < sh.rows; ++r) {
                            for (std::size_t b = 0u; b < nb; ++b) {
                                fill_rand(gv[r].data() + off + b * stride, half_n, rng);
                                fill_rand(gv[r].data() + off + b * stride + pb, half_n, rng);
                            }
                            wv[r] = gv[r];
                            gp[r] = gv[r].data() + off;
                            wp[r] = wv[r].data() + off;
                        }
                        kt.gf32_split_matvec(mat.data(), sh.rows, sh.cols, ip.data(), gp.data(), pb, nb, acc);
                        ref_kt.gf32_split_matvec(mat.data(), sh.rows, sh.cols, ip.data(), wp.data(), pb, nb, acc);
                        for (std::size_t r = 0u; r < sh.rows; ++r) {
                            if (gv[r] != wv[r] || !check_canaries(gv[r], off, span, "c2_gf32_split_small")) {
                                std::fprintf(stderr, "FAIL [%s]: c2 gf32_split_matvec %zux%zu pb=%zu nb=%zu acc=%d r=%zu\n",
                                             isa_name(kt.isa), sh.rows, sh.cols, pb, nb, acc ? 1 : 0, r);
                                return false;
                            }
                            if ((pb & 1u) != 0u) {
                                for (std::size_t b = 0u; b < nb; ++b) {
                                    const std::size_t bbase = off + b * stride;
                                    if (gv[r][bbase + pb - 1u] != kCanary ||
                                        gv[r][bbase + 2u * pb - 1u] != kCanary) {
                                        std::fprintf(stderr, "FAIL [%s]: c2 gf32_split odd byte clobbered pb=%zu\n",
                                                     isa_name(kt.isa), pb);
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        /* 13a-ii. Small-plane mathematical equivalence: gf32_split_matvec == gf32_mul_add_batch */
        const std::size_t eq_planes[] = {16u, 32u, 64u};
        for (const std::size_t pb : eq_planes) {
            const std::size_t rows = 5u, cols = 6u, nb = 17u;
            const std::size_t total_b = pb * 2u * nb;
            std::vector<uint32_t> mat(rows * cols);
            for (std::size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<uint32_t>(splitmix64(rng));
            std::vector<std::vector<uint8_t>> p_in(cols, std::vector<uint8_t>(total_b));
            std::vector<std::vector<uint8_t>> s_in(cols, std::vector<uint8_t>(total_b));
            std::vector<const uint8_t*> pip(cols), sip(cols);
            for (std::size_t c = 0u; c < cols; ++c) {
                fill_rand(p_in[c].data(), total_b, rng);
                for (std::size_t b = 0u; b < nb; ++b) {
                    const std::size_t boff = b * pb * 2u;
                    for (std::size_t e = 0u; e < pb / 2u; ++e) {
                        s_in[c][boff + e * 2u]           = p_in[c][boff + e * 4u];
                        s_in[c][boff + e * 2u + 1u]      = p_in[c][boff + e * 4u + 1u];
                        s_in[c][boff + pb + e * 2u]      = p_in[c][boff + e * 4u + 2u];
                        s_in[c][boff + pb + e * 2u + 1u] = p_in[c][boff + e * 4u + 3u];
                    }
                }
                pip[c] = p_in[c].data();
                sip[c] = s_in[c].data();
            }
            for (const bool acc : {false, true}) {
                std::vector<std::vector<uint8_t>> p_out(rows, std::vector<uint8_t>(total_b));
                std::vector<std::vector<uint8_t>> s_out(rows, std::vector<uint8_t>(total_b));
                std::vector<uint8_t*> pop(rows), sop(rows);
                for (std::size_t r = 0u; r < rows; ++r) {
                    fill_rand(p_out[r].data(), total_b, rng);
                    for (std::size_t b = 0u; b < nb; ++b) {
                        const std::size_t boff = b * pb * 2u;
                        for (std::size_t e = 0u; e < pb / 2u; ++e) {
                            s_out[r][boff + e * 2u]           = p_out[r][boff + e * 4u];
                            s_out[r][boff + e * 2u + 1u]      = p_out[r][boff + e * 4u + 1u];
                            s_out[r][boff + pb + e * 2u]      = p_out[r][boff + e * 4u + 2u];
                            s_out[r][boff + pb + e * 2u + 1u] = p_out[r][boff + e * 4u + 3u];
                        }
                    }
                    pop[r] = p_out[r].data();
                    sop[r] = s_out[r].data();
                }
                kt.gf32_mul_add_batch(mat.data(), rows, cols, pip.data(), pop.data(), total_b, acc);
                kt.gf32_split_matvec(mat.data(), rows, cols, sip.data(), sop.data(), pb, nb, acc);
                for (std::size_t r = 0u; r < rows; ++r) {
                    for (std::size_t b = 0u; b < nb; ++b) {
                        const std::size_t boff = b * pb * 2u;
                        for (std::size_t e = 0u; e < pb / 2u; ++e) {
                            if (s_out[r][boff + e * 2u]           != p_out[r][boff + e * 4u] ||
                                s_out[r][boff + e * 2u + 1u]      != p_out[r][boff + e * 4u + 1u] ||
                                s_out[r][boff + pb + e * 2u]      != p_out[r][boff + e * 4u + 2u] ||
                                s_out[r][boff + pb + e * 2u + 1u] != p_out[r][boff + e * 4u + 3u]) {
                                std::fprintf(stderr, "FAIL [%s]: c2 gf32 small-plane equiv pb=%zu acc=%d r=%zu b=%zu\n",
                                             isa_name(kt.isa), pb, acc ? 1 : 0, r, b);
                                return false;
                            }
                        }
                    }
                }
            }
        }

        /* 13b. xor_multi_region 4 KiB multi-strip sweep (cnt=2..17, distinct per-source canaries) + multi-strip cnt==1 self-alias */
        const std::size_t xm_cnts[] = {2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 17u};
        const std::size_t xm_lens[] = {4095u, 4096u, 4097u, 8192u, 8257u, 16449u};
        for (const std::size_t cnt : xm_cnts) {
            for (const std::size_t len : xm_lens) {
                if (len == 16449u && cnt != 4u && cnt != 8u && cnt != 9u && cnt != 17u) continue;
                const std::size_t off   = kGuard + ((cnt + len) % 7u);
                const std::size_t total = off + len + kGuard;
                std::vector<std::vector<uint8_t>> sv(cnt);
                std::vector<const uint8_t*> sp(cnt);
                for (std::size_t k = 0u; k < cnt; ++k) {
                    const uint8_t src_canary = static_cast<uint8_t>(0x31u + 17u * k);
                    sv[k].assign(total, src_canary);
                    fill_rand(sv[k].data() + off, len, rng);
                    sp[k] = sv[k].data() + off;
                }
                for (const bool acc : {false, true}) {
                    std::vector<uint8_t> got(total, kCanary), want(total, kCanary);
                    fill_rand(got.data() + off, len, rng);
                    want = got;
                    kt.xor_multi_region(got.data() + off, sp.data(), cnt, len, acc);
                    ref_kt.xor_multi_region(want.data() + off, sp.data(), cnt, len, acc);
                    if (got != want || !check_canaries(got, off, len, "c2_xor_multi_strip")) {
                        std::fprintf(stderr, "FAIL [%s]: c2 xor_multi_region cnt=%zu len=%zu acc=%d\n",
                                     isa_name(kt.isa), cnt, len, acc ? 1 : 0);
                        return false;
                    }
                }
            }
        }
        {
            const std::size_t len = 8257u;
            const std::size_t off = kGuard + 3u;
            const std::size_t total = off + len + kGuard;
            std::vector<uint8_t> orig(total, kCanary);
            fill_rand(orig.data() + off, len, rng);
            std::vector<uint8_t> s_copy = orig;
            const uint8_t* sp[1] = {s_copy.data() + off};
            kt.xor_multi_region(s_copy.data() + off, sp, 1u, len, false);
            if (s_copy != orig || !check_canaries(s_copy, off, len, "c2_xor_multi_self_ow")) return false;
            kt.xor_multi_region(s_copy.data() + off, sp, 1u, len, true);
            for (std::size_t i = 0u; i < len; ++i) {
                if (s_copy[off + i] != 0u) return false;
            }
            if (!check_canaries(s_copy, off, len, "c2_xor_multi_self_acc")) return false;
        }

        /* 13c. gf8_lincomb mixed {0, 1, >1} split thresholds & multi-strip boundaries */
        const std::size_t lc8_lens[] = {1u, 15u, 16u, 31u, 32u, 63u, 64u, 65u, 129u, 4095u, 4096u, 4097u, 8257u};
        for (const std::size_t len : lc8_lens) {
            const std::size_t cnt = 13u;
            const std::size_t off = kGuard + (len % 7u);
            const std::size_t total = off + len + kGuard;
            std::vector<std::vector<uint8_t>> sv(cnt, std::vector<uint8_t>(total, kCanary));
            std::vector<const uint8_t*> base_sp(cnt);
            for (std::size_t k = 0u; k < cnt; ++k) {
                fill_rand(sv[k].data() + off, len, rng);
                base_sp[k] = sv[k].data() + off;
            }
            /* 4 coeff patterns:
             *   0: ones_n==1, mul_n==5 (below non-GFNI 2-pass threshold)
             *   1: ones_n==2, mul_n==5 (at non-GFNI 2-pass threshold)
             *   2: ones_n==6, mul_n==4 + 3 sparse zero nullptr cols
             *   3: ones_n==0, mul_n==13 (pure general >8-way chunking) */
            for (unsigned pat = 0u; pat < 4u; ++pat) {
                std::vector<const uint8_t*> sp = base_sp;
                std::vector<uint8_t> cf(cnt, 0u);
                if (pat == 0u) {
                    cf[0] = 1u;
                    for (std::size_t k = 1u; k < 6u; ++k) cf[k] = static_cast<uint8_t>(0x11u * k + 2u);
                    for (std::size_t k = 6u; k < cnt; ++k) { cf[k] = 0u; sp[k] = nullptr; }
                } else if (pat == 1u) {
                    cf[0] = 1u; cf[3] = 1u;
                    cf[1] = 0x29u; cf[2] = 0xE1u; cf[4] = 0x03u; cf[5] = 0x80u; cf[6] = 0xFFu;
                    for (std::size_t k = 7u; k < cnt; ++k) { cf[k] = 0u; sp[k] = nullptr; }
                } else if (pat == 2u) {
                    for (std::size_t k = 0u; k < 6u; ++k) cf[k] = 1u;
                    cf[6] = 0u; sp[6] = nullptr; cf[7] = 0u; sp[7] = nullptr; cf[8] = 0u; sp[8] = nullptr;
                    cf[9] = 0x02u; cf[10] = 0x1Bu; cf[11] = 0x7Fu; cf[12] = 0xC3u;
                } else {
                    for (std::size_t k = 0u; k < cnt; ++k) cf[k] = static_cast<uint8_t>(0x13u * (k + 1u) + 2u);
                }
                for (const bool acc : {false, true}) {
                    std::vector<uint8_t> got(total, kCanary), want(total, kCanary);
                    fill_rand(got.data() + off, len, rng);
                    want = got;
                    kt.gf8_lincomb(got.data() + off, sp.data(), cf.data(), cnt, len, acc);
                    ref_kt.gf8_lincomb(want.data() + off, sp.data(), cf.data(), cnt, len, acc);
                    if (got != want || !check_canaries(got, off, len, "c2_gf8_lincomb_mix")) {
                        std::fprintf(stderr, "FAIL [%s]: c2 gf8_lincomb pat=%u len=%zu acc=%d\n",
                                     isa_name(kt.isa), pat, len, acc ? 1 : 0);
                        return false;
                    }
                }
            }
        }

        /* 13d. gf16_lincomb & gf16_mul_add_batch 4 KiB multi-strip + odd trailing byte */
        const std::size_t lc16_c2_lens[] = {3u, 33u, 65u, 129u, 4094u, 4096u, 4097u, 4098u, 8259u};
        for (const std::size_t len : lc16_c2_lens) {
            const std::size_t even_len = len & ~std::size_t(1u);
            const std::size_t cnt = 11u;
            const std::size_t off = kGuard + (len % 5u);
            const std::size_t total = off + len + kGuard;
            std::vector<std::vector<uint8_t>> sv(cnt, std::vector<uint8_t>(total, kCanary));
            std::vector<const uint8_t*> sp(cnt);
            std::vector<uint16_t> cf(cnt);
            for (std::size_t k = 0u; k < cnt; ++k) {
                fill_rand(sv[k].data() + off, len, rng);
                sp[k] = sv[k].data() + off;
                cf[k] = static_cast<uint16_t>(splitmix64(rng) & 0xFFFFu);
            }
            cf[0] = 0u; sp[0] = nullptr;
            cf[1] = 1u;
            cf[2] = 0x0053u;
            cf[3] = 0x0100u;
            cf[4] = 0x203Au;
            for (const bool acc : {false, true}) {
                std::vector<uint8_t> got(total, kCanary), want(total, kCanary);
                fill_rand(got.data() + off, even_len, rng);
                want = got;
                kt.gf16_lincomb(got.data() + off, sp.data(), cf.data(), cnt, len, acc);
                ref_kt.gf16_lincomb(want.data() + off, sp.data(), cf.data(), cnt, len, acc);
                if (got != want || !check_canaries(got, off, even_len, "c2_gf16_lincomb_strip")) {
                    std::fprintf(stderr, "FAIL [%s]: c2 gf16_lincomb len=%zu acc=%d\n",
                                 isa_name(kt.isa), len, acc ? 1 : 0);
                    return false;
                }
            }
        }
        const Shape b16_c2_shapes[] = {{1u, 9u}, {2u, 8u}, {3u, 11u}, {4u, 9u}, {5u, 7u}, {8u, 11u}};
        const std::size_t b16_c2_lens[] = {33u, 4096u, 4097u, 8259u};
        for (const Shape sh : b16_c2_shapes) {
            std::vector<uint16_t> mat(sh.rows * sh.cols);
            for (std::size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<uint16_t>(splitmix64(rng) & 0xFFFFu);
            for (std::size_t r = 0u; r < sh.rows; ++r) mat[r * sh.cols + 2u] = 0u;
            for (const std::size_t len : b16_c2_lens) {
                const std::size_t even_len = len & ~std::size_t(1u);
                const std::size_t off = kGuard + ((sh.rows + len) % 5u);
                const std::size_t total = off + len + kGuard;
                std::vector<std::vector<uint8_t>> iv(sh.cols, std::vector<uint8_t>(total, kCanary));
                std::vector<const uint8_t*> ip(sh.cols, nullptr);
                for (std::size_t c = 0u; c < sh.cols; ++c) {
                    if (c == 2u) continue;
                    fill_rand(iv[c].data() + off, len, rng);
                    ip[c] = iv[c].data() + off;
                }
                for (const bool acc : {false, true}) {
                    std::vector<std::vector<uint8_t>> gv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<std::vector<uint8_t>> wv(sh.rows, std::vector<uint8_t>(total, kCanary));
                    std::vector<uint8_t*> gp(sh.rows), wp(sh.rows);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        fill_rand(gv[r].data() + off, even_len, rng);
                        wv[r] = gv[r];
                        gp[r] = gv[r].data() + off;
                        wp[r] = wv[r].data() + off;
                    }
                    kt.gf16_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.data(), gp.data(), len, acc);
                    ref_kt.gf16_mul_add_batch(mat.data(), sh.rows, sh.cols, ip.data(), wp.data(), len, acc);
                    for (std::size_t r = 0u; r < sh.rows; ++r) {
                        if (gv[r] != wv[r] || !check_canaries(gv[r], off, even_len, "c2_gf16_batch_strip")) {
                            std::fprintf(stderr, "FAIL [%s]: c2 gf16_mul_add_batch %zux%zu len=%zu acc=%d r=%zu\n",
                                         isa_name(kt.isa), sh.rows, sh.cols, len, acc ? 1 : 0, r);
                            return false;
                        }
                    }
                }
            }
        }
    }

    /* Track-4 Cyc230 Kernels: e16_xor_mul_gamma_pow_aos & t16_wire_reciprocal */
    {
        if (kt.e16_xor_mul_gamma_pow_aos == nullptr || kt.t16_wire_reciprocal == nullptr) {
            std::fprintf(stderr, "FAIL [%s]: null Track-4 Cyc230 kernel pointers\n", isa_name(kt.isa));
            return false;
        }
        const std::size_t gp_lens[] = {0u, 16u, 32u, 48u, 64u, 80u, 128u, 240u, 272u, 1040u};
        const uint32_t gp_pows[] = {2u, 4u, 8u, 16u};
        for (const uint32_t pw : gp_pows) {
            for (const std::size_t len : gp_lens) {
                const std::size_t off = kGuard;
                const std::size_t total = off + len + kGuard;
                std::vector<uint8_t> src(total, kCanary), got(total, kCanary), want(total, kCanary), alg(total, kCanary);
                if (len > 0u) {
                    fill_rand(src.data() + off, len, rng);
                    fill_rand(got.data() + off, len, rng);
                }
                want = got;
                alg  = got;
                kt.e16_xor_mul_gamma_pow_aos(pw, src.data() + off, got.data() + off, len);
                ref_kt.e16_xor_mul_gamma_pow_aos(pw, src.data() + off, want.data() + off, len);

                /* Algebraic ground-truth: compose e16_mul_gamma_aos pw times and XOR into alg! */
                if (len > 0u) {
                    std::vector<uint8_t> cur(src.data() + off, src.data() + off + len);
                    std::vector<uint8_t> nxt(len);
                    for (uint32_t step = 0u; step < pw; ++step) {
                        ref_kt.e16_mul_gamma_aos(cur.data(), nxt.data(), len);
                        cur.swap(nxt);
                    }
                    ref_kt.xor_acc(alg.data() + off, cur.data(), len);
                }
                if (got != want || got != alg || !check_canaries(got, off, len, "e16_xor_mul_gamma_pow_aos")) {
                    std::fprintf(stderr, "FAIL [%s]: e16_xor_mul_gamma_pow_aos exp=%u len=%zu\n",
                                 isa_name(kt.isa), pw, len);
                    return false;
                }
                /* B-P2-01: Exact in-place alias (dst == src): dst_new = src ^ (gamma^pw * src). */
                std::vector<uint8_t> inp = src;
                std::vector<uint8_t> inp_want = src;
                kt.e16_xor_mul_gamma_pow_aos(pw, inp.data() + off, inp.data() + off, len);
                ref_kt.e16_xor_mul_gamma_pow_aos(pw, src.data() + off, inp_want.data() + off, len);
                if (inp != inp_want || !check_canaries(inp, off, len, "e16_xor_mul_gamma_pow_aos_inplace")) {
                    std::fprintf(stderr, "FAIL [%s]: e16_xor_mul_gamma_pow_aos in-place alias exp=%u len=%zu\n",
                                 isa_name(kt.isa), pw, len);
                    return false;
                }
            }
        }

        /* B-P1-01: Full dim=1..16 x tight/non-tight stride x n_st=0 + n_st=1..15..65 sweep
         * on tight end-aligned unpadded buffers with an independent coupled-recurrence residual
         * oracle Y_{i,j} ^ gamma * sum_k B_{i,k} Y_{j,k} == R_{i,j} over E_16! */
        auto ref_gf8_inv = [](uint8_t x) -> uint8_t {
            if (x == 0u) return 0u;
            uint8_t r = 1u, b = x, e = 254u;
            while (e != 0u) {
                if ((e & 1u) != 0u) r = ref_gf8_mul(r, b);
                b = ref_gf8_mul(b, b);
                e = static_cast<uint8_t>(e >> 1u);
            }
            return r;
        };
        auto build_valid_wire_inv = [&](uint32_t dim, std::vector<uint8_t>& B, std::vector<uint8_t>& inv) -> bool {
            const uint32_t dim2 = dim * dim;
            auto sq_mm = [&](const uint8_t* A, const uint8_t* M, uint8_t* C) {
                std::fill(C, C + dim2, uint8_t(0u));
                for (uint32_t i = 0u; i < dim; ++i) {
                    for (uint32_t k = 0u; k < dim; ++k) {
                        const uint8_t a = A[i * dim + k];
                        if (a == 0u) continue;
                        for (uint32_t j = 0u; j < dim; ++j) {
                            C[i * dim + j] = static_cast<uint8_t>(C[i * dim + j] ^ ref_gf8_mul(a, M[k * dim + j]));
                        }
                    }
                }
            };
            for (uint32_t attempt = 0u; attempt < 32u; ++attempt) {
                if (attempt < 24u) {
                    fill_rand(B.data(), dim2, rng);
                } else {
                    std::fill(B.begin(), B.end(), uint8_t(0u));
                }
                uint8_t Bp[9][256] = {};
                for (uint32_t i = 0u; i < dim; ++i) Bp[0][i * dim + i] = 1u;
                for (uint32_t p = 1u; p <= 8u; ++p) sq_mm(Bp[p - 1u], B.data(), Bp[p]);

                /* m_sys = I + T^13 + T^14 + 0x07 * T^16 (since gamma^16 + gamma^3 + gamma^2 + 0x07 == 0) */
                std::vector<uint8_t> sys(static_cast<std::size_t>(dim2) * dim2, 0u);
                for (uint32_t u = 0u; u < dim; ++u) {
                    for (uint32_t v = 0u; v < dim; ++v) {
                        uint8_t* out_row = sys.data() + static_cast<std::size_t>(u * dim + v) * dim2;
                        out_row[u * dim + v] ^= 1u;
                        for (uint32_t a = 0u; a < dim; ++a) {
                            for (uint32_t b = 0u; b < dim; ++b) {
                                const uint8_t t13 = ref_gf8_mul(Bp[7][u * dim + b], Bp[6][v * dim + a]);
                                const uint8_t t14 = ref_gf8_mul(Bp[7][u * dim + a], Bp[7][v * dim + b]);
                                const uint8_t t16 = ref_gf8_mul(0x07u, ref_gf8_mul(Bp[8][u * dim + a], Bp[8][v * dim + b]));
                                out_row[a * dim + b] = static_cast<uint8_t>(out_row[a * dim + b] ^ t13 ^ t14 ^ t16);
                            }
                        }
                    }
                }
                std::fill(inv.begin(), inv.end(), uint8_t(0u));
                for (uint32_t r = 0u; r < dim2; ++r) inv[static_cast<std::size_t>(r) * dim2 + r] = 1u;
                bool ok = true;
                for (uint32_t col = 0u; col < dim2; ++col) {
                    uint32_t piv = col;
                    while (piv < dim2 && sys[static_cast<std::size_t>(piv) * dim2 + col] == 0u) ++piv;
                    if (piv == dim2) { ok = false; break; }
                    if (piv != col) {
                        for (uint32_t c = 0u; c < dim2; ++c) {
                            std::swap(sys[static_cast<std::size_t>(col) * dim2 + c], sys[static_cast<std::size_t>(piv) * dim2 + c]);
                            std::swap(inv[static_cast<std::size_t>(col) * dim2 + c], inv[static_cast<std::size_t>(piv) * dim2 + c]);
                        }
                    }
                    const uint8_t sc = ref_gf8_inv(sys[static_cast<std::size_t>(col) * dim2 + col]);
                    for (uint32_t c = col; c < dim2; ++c) sys[static_cast<std::size_t>(col) * dim2 + c] = ref_gf8_mul(sys[static_cast<std::size_t>(col) * dim2 + c], sc);
                    for (uint32_t c = 0u; c < dim2; ++c)   inv[static_cast<std::size_t>(col) * dim2 + c] = ref_gf8_mul(inv[static_cast<std::size_t>(col) * dim2 + c], sc);
                    for (uint32_t r = 0u; r < dim2; ++r) {
                        if (r == col) continue;
                        const uint8_t f = sys[static_cast<std::size_t>(r) * dim2 + col];
                        if (f == 0u) continue;
                        for (uint32_t c = col; c < dim2; ++c) sys[static_cast<std::size_t>(r) * dim2 + c] ^= ref_gf8_mul(f, sys[static_cast<std::size_t>(col) * dim2 + c]);
                        for (uint32_t c = 0u; c < dim2; ++c)   inv[static_cast<std::size_t>(r) * dim2 + c] ^= ref_gf8_mul(f, inv[static_cast<std::size_t>(col) * dim2 + c]);
                    }
                }
                if (ok) return true;
            }
            return false;
        };

        const std::size_t wire_nsts[] = {
            1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u,
            16u, 17u, 31u, 32u, 33u, 48u, 63u, 64u, 65u
        };
        std::vector<uint8_t> work_got(327680u, 0u), work_want(327680u, 0u);
        for (uint32_t dim = 1u; dim <= 16u; ++dim) {
            const uint32_t dim2 = dim * dim;
            std::vector<uint8_t> B(dim2), inv(static_cast<std::size_t>(dim2) * dim2);
            if (!build_valid_wire_inv(dim, B, inv)) {
                std::fprintf(stderr, "FAIL [%s]: failed to build nonsingular wire inv for dim=%u\n", isa_name(kt.isa), dim);
                return false;
            }

            /* Verify n_st == 0 is a strict no-op! */
            {
                std::vector<uint8_t> noop_buf(static_cast<std::size_t>(dim2) * 16u, kCanary);
                const std::vector<uint8_t> noop_snap = noop_buf;
                kt.t16_wire_reciprocal(dim, B.data(), inv.data(), noop_buf.data(),
                                       work_got.data(), dim, 0u, 16u);
                if (noop_buf != noop_snap) {
                    std::fprintf(stderr, "FAIL [%s]: t16_wire_reciprocal n_st=0 mutated D_aos at dim=%u\n", isa_name(kt.isa), dim);
                    return false;
                }
            }

            std::size_t strides[3] = {dim, (dim < 16u) ? (dim + 1u) : dim, 16u};
            for (uint32_t si = 0u; si < 3u; ++si) {
                const std::size_t m_stride = strides[si];
                bool dup_stride = false;
                for (uint32_t prev = 0u; prev < si; ++prev) {
                    if (strides[prev] == m_stride) dup_stride = true;
                }
                if (dup_stride) continue;

                for (const std::size_t n_st : wire_nsts) {
                    const std::size_t tile_bytes = n_st * 16u; /* Tight unpadded tile_bytes! */
                    const std::size_t unalign_off = (n_st & 1u) ? (kGuard + 1u) : (kGuard + 7u);
                    const std::size_t active_span = ((static_cast<std::size_t>(dim - 1u) * m_stride + (dim - 1u)) + 1u) * tile_bytes;
                    const std::size_t alloc_bytes = unalign_off + active_span; /* Tight end: 0 trailing bytes after last cell! */
                    std::vector<uint8_t> raw_got(alloc_bytes, kCanary), raw_want(alloc_bytes, kCanary);
                    fill_rand(raw_got.data() + unalign_off, active_span, rng);
                    raw_want = raw_got;
                    const std::vector<uint8_t> rhs_snap(raw_got.data() + unalign_off, raw_got.data() + alloc_bytes);

                    kt.t16_wire_reciprocal(dim, B.data(), inv.data(), raw_got.data() + unalign_off,
                                           work_got.data(), m_stride, n_st, tile_bytes);
                    ref_kt.t16_wire_reciprocal(dim, B.data(), inv.data(), raw_want.data() + unalign_off,
                                               work_want.data(), m_stride, n_st, tile_bytes);
                    if (raw_got != raw_want) {
                        std::fprintf(stderr, "FAIL [%s]: t16_wire_reciprocal dim=%u stride=%zu n_st=%zu\n",
                                     isa_name(kt.isa), dim, m_stride, n_st);
                        return false;
                    }
                    for (std::size_t g = 0u; g < unalign_off; ++g) {
                        if (raw_got[g] != kCanary) {
                            std::fprintf(stderr, "FAIL [%s]: t16_wire_reciprocal leading canary clobbered dim=%u n_st=%zu\n",
                                         isa_name(kt.isa), dim, n_st);
                            return false;
                        }
                    }

                    const uint8_t* y_base = raw_got.data() + unalign_off;
                    if (m_stride > dim) {
                        for (uint32_t i = 0u; i + 1u < dim; ++i) {
                            for (std::size_t c = dim; c < m_stride; ++c) {
                                const std::size_t pad_off = (static_cast<std::size_t>(i) * m_stride + c) * tile_bytes;
                                if (std::memcmp(y_base + pad_off, rhs_snap.data() + pad_off, tile_bytes) != 0) {
                                    std::fprintf(stderr, "FAIL [%s]: t16_wire_reciprocal clobbered stride gap dim=%u stride=%zu\n",
                                                 isa_name(kt.isa), dim, m_stride);
                                    return false;
                                }
                            }
                        }
                    }
                    if (m_stride == dim && (n_st == 1u || n_st == 7u || n_st == 15u || n_st == 17u || n_st == 65u)) {
                        std::vector<uint8_t> lin(tile_bytes), glin(tile_bytes);
                        for (uint32_t i = 0u; i < dim; ++i) {
                            for (uint32_t j = 0u; j < dim; ++j) {
                                std::fill(lin.begin(), lin.end(), uint8_t(0u));
                                for (uint32_t k = 0u; k < dim; ++k) {
                                    const uint8_t bik = B[i * dim + k];
                                    if (bik == 0u) continue;
                                    const uint8_t* y_jk = y_base + (static_cast<std::size_t>(j) * m_stride + k) * tile_bytes;
                                    ref_kt.gf8_muladd(lin.data(), y_jk, bik, tile_bytes);
                                }
                                ref_kt.e16_mul_gamma_aos(lin.data(), glin.data(), tile_bytes);
                                const uint8_t* y_ij = y_base + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes;
                                const uint8_t* r_ij = rhs_snap.data() + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes;
                                for (std::size_t b = 0u; b < tile_bytes; ++b) {
                                    if (static_cast<uint8_t>(y_ij[b] ^ glin[b]) != r_ij[b]) {
                                        std::fprintf(stderr, "FAIL [%s]: t16_wire_reciprocal algebraic residual mismatch dim=%u n_st=%zu cell=(%u,%u)\n",
                                                     isa_name(kt.isa), dim, n_st, i, j);
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return true;
}

bool test_dispatch_wrappers(const lynx_internal::KernelTable& ref_kt) {
    uint64_t rng = UINT64_C(0xCAFEBABE13370001);
    const std::size_t len = 258u;
    std::vector<uint8_t> a(len), b(len), c(len), d(len), dst_got(len), dst_want(len);
    fill_rand(a.data(), len, rng);
    fill_rand(b.data(), len, rng);
    fill_rand(c.data(), len, rng);
    fill_rand(d.data(), len, rng);

    dst_got = a; dst_want = a;
    lynx_internal::xor_dispatch(dst_got.data(), b.data(), len);
    ref_kt.xor_acc(dst_want.data(), b.data(), len);
    if (dst_got != dst_want) return false;

    std::fill(dst_got.begin(), dst_got.end(), static_cast<uint8_t>(0x5Au));
    dst_want = dst_got;
    lynx_internal::xor_diff_dispatch(a.data(), b.data(), dst_got.data(), len);
    ref_kt.xor_diff(a.data(), b.data(), dst_want.data(), len);
    if (dst_got != dst_want) return false;

    lynx_internal::gf8_mul_dispatch(dst_got.data(), a.data(), 0x29u, len);
    ref_kt.gf8_mul(dst_want.data(), a.data(), 0x29u, len);
    if (dst_got != dst_want) return false;

    lynx_internal::gf8_muladd_dispatch(dst_got.data(), b.data(), 0xE1u, len);
    ref_kt.gf8_muladd(dst_want.data(), b.data(), 0xE1u, len);
    if (dst_got != dst_want) return false;

    lynx_internal::gf8_muladd_2way_dispatch(dst_got.data(), a.data(), 0x03u, b.data(), 0x20u, len);
    ref_kt.gf8_muladd_2way(dst_want.data(), a.data(), 0x03u, b.data(), 0x20u, len);
    if (dst_got != dst_want) return false;

    lynx_internal::gf8_muladd_4way_dispatch(
        dst_got.data(), a.data(), 0x11u, b.data(), 0x22u, c.data(), 0x33u, d.data(), 0x44u, len);
    ref_kt.gf8_muladd_4way(
        dst_want.data(), a.data(), 0x11u, b.data(), 0x22u, c.data(), 0x33u, d.data(), 0x44u, len);
    if (dst_got != dst_want) return false;

    const uint8_t m8[4] = {0x02u, 0x29u, 0xE1u, 0x01u};
    const uint8_t* ins[2] = {a.data(), b.data()};
    std::vector<uint8_t> o0(len), o1(len), w0(len), w1(len);
    uint8_t* outs_g[2] = {o0.data(), o1.data()};
    uint8_t* outs_w[2] = {w0.data(), w1.data()};
    lynx_internal::gf8_matvec_dispatch(m8, 2u, 2u, ins, outs_g, len, false);
    ref_kt.gf8_matvec(m8, 2u, 2u, ins, outs_w, len, false);
    if (o0 != w0 || o1 != w1) return false;

    lynx_internal::gf16_mul_dispatch(dst_got.data(), a.data(), 0x203Au, len);
    ref_kt.gf16_mul(dst_want.data(), a.data(), 0x203Au, len);
    if (dst_got != dst_want) return false;

    lynx_internal::gf16_muladd_dispatch(dst_got.data(), b.data(), 0xF414u, len);
    ref_kt.gf16_muladd(dst_want.data(), b.data(), 0xF414u, len);
    if (dst_got != dst_want) return false;

    const uint16_t m16[4] = {0x0108u, 0x203Au, 0xF414u, 0x0051u};
    lynx_internal::gf16_matvec_dispatch(m16, 2u, 2u, ins, outs_g, len, false);
    ref_kt.gf16_matvec(m16, 2u, 2u, ins, outs_w, len, false);
    if (o0 != w0 || o1 != w1) return false;

    /* Cycle-1 additive batch, lincomb, GF(2^32) split, and transpose dispatch wrappers. */
    const uint8_t* ins4[4] = {a.data(), b.data(), c.data(), d.data()};
    dst_got = a; dst_want = a;
    lynx_internal::xor_multi_region_dispatch(dst_got.data(), ins4, 4u, len, true);
    ref_kt.xor_multi_region(dst_want.data(), ins4, 4u, len, true);
    if (dst_got != dst_want) return false;

    const uint8_t lc8[4] = {0x01u, 0x29u, 0xE1u, 0x03u};
    lynx_internal::gf8_lincomb_dispatch(dst_got.data(), ins4, lc8, 4u, len, false);
    ref_kt.gf8_lincomb(dst_want.data(), ins4, lc8, 4u, len, false);
    if (dst_got != dst_want) return false;

    const uint16_t lc16[4] = {0x0001u, 0x0108u, 0x203Au, 0xF414u};
    lynx_internal::gf16_lincomb_dispatch(dst_got.data(), ins4, lc16, 4u, len, false);
    ref_kt.gf16_lincomb(dst_want.data(), ins4, lc16, 4u, len, false);
    if (dst_got != dst_want) return false;

    const std::size_t len32 = 260u;
    std::vector<uint8_t> a32(len32), b32(len32), g32_0(len32), g32_1(len32), w32_0(len32), w32_1(len32);
    fill_rand(a32.data(), len32, rng);
    fill_rand(b32.data(), len32, rng);
    const uint8_t* ins32[2] = {a32.data(), b32.data()};
    uint8_t* og32[2] = {g32_0.data(), g32_1.data()};
    uint8_t* ow32[2] = {w32_0.data(), w32_1.data()};
    const uint32_t m32[4] = {0x203A0108u, 0xF4140051u, 0xDEADBEEFu, 0x00010001u};
    lynx_internal::gf32_lincomb_dispatch(g32_0.data(), ins32, m32, 2u, len32, false);
    ref_kt.gf32_lincomb(w32_0.data(), ins32, m32, 2u, len32, false);
    if (g32_0 != w32_0) return false;

    std::fill(o0.begin(), o0.end(), static_cast<uint8_t>(0xA5u));
    std::fill(o1.begin(), o1.end(), static_cast<uint8_t>(0x5Au));
    w0 = o0; w1 = o1;
    lynx_internal::gf8_mul_add_batch_dispatch(m8, 2u, 2u, ins, outs_g, len, false);
    ref_kt.gf8_mul_add_batch(m8, 2u, 2u, ins, outs_w, len, false);
    if (o0 != w0 || o1 != w1) return false;

    std::fill(o0.begin(), o0.end(), static_cast<uint8_t>(0x3Cu));
    std::fill(o1.begin(), o1.end(), static_cast<uint8_t>(0xC3u));
    w0 = o0; w1 = o1;
    lynx_internal::gf16_mul_add_batch_dispatch(m16, 2u, 2u, ins, outs_g, len, false);
    ref_kt.gf16_mul_add_batch(m16, 2u, 2u, ins, outs_w, len, false);
    if (o0 != w0 || o1 != w1) return false;

    std::fill(g32_0.begin(), g32_0.end(), static_cast<uint8_t>(0x69u));
    std::fill(g32_1.begin(), g32_1.end(), static_cast<uint8_t>(0x96u));
    w32_0 = g32_0; w32_1 = g32_1;
    lynx_internal::gf32_mul_add_batch_dispatch(m32, 2u, 2u, ins32, og32, len32, false);
    ref_kt.gf32_mul_add_batch(m32, 2u, 2u, ins32, ow32, len32, false);
    if (g32_0 != w32_0 || g32_1 != w32_1) return false;

    std::vector<uint8_t> sp_a(512u), sp_b(512u), sp_g0(512u), sp_g1(512u), sp_w0(512u), sp_w1(512u);
    fill_rand(sp_a.data(), 512u, rng);
    fill_rand(sp_b.data(), 512u, rng);
    const uint8_t* sp_in[2] = {sp_a.data(), sp_b.data()};
    uint8_t* sp_og[2] = {sp_g0.data(), sp_g1.data()};
    uint8_t* sp_ow[2] = {sp_w0.data(), sp_w1.data()};
    lynx_internal::gf32_split_matvec_dispatch(m32, 2u, 2u, sp_in, sp_og, 128u, 2u, false);
    ref_kt.gf32_split_matvec(m32, 2u, 2u, sp_in, sp_ow, 128u, 2u, false);
    if (sp_g0 != sp_w0 || sp_g1 != sp_w1) return false;

    const std::size_t n_str = 67u;
    std::vector<uint8_t> aos_in(n_str * 16u), aos_rt(n_str * 16u, static_cast<uint8_t>(0x5Au));
    std::vector<uint8_t> aos_want(n_str * 16u, static_cast<uint8_t>(0x5Au));
    fill_rand(aos_in.data(), aos_in.size(), rng);
    std::vector<std::vector<uint8_t>> lanes_g(16u, std::vector<uint8_t>(n_str, static_cast<uint8_t>(0xA5u)));
    std::vector<std::vector<uint8_t>> lanes_w(16u, std::vector<uint8_t>(n_str, static_cast<uint8_t>(0xA5u)));
    uint8_t* lp[16]{};
    uint8_t* lwp[16]{};
    const uint8_t* lcp[16]{};
    const uint8_t* lwcp[16]{};
    for (std::size_t l = 0u; l < 16u; ++l) {
        lp[l] = lanes_g[l].data();
        lcp[l] = lp[l];
        lwp[l] = lanes_w[l].data();
        lwcp[l] = lwp[l];
    }
    lynx_internal::aos16_to_soa16_dispatch(aos_in.data(), lp, n_str);
    ref_kt.aos16_to_soa16(aos_in.data(), lwp, n_str);
    if (lanes_g != lanes_w) return false;
    lynx_internal::soa16_to_aos16_dispatch(lcp, aos_rt.data(), n_str);
    ref_kt.soa16_to_aos16(lwcp, aos_want.data(), n_str);
    if (aos_rt != aos_want || aos_rt != aos_in) return false;

    return true;
}

} // namespace

int main() {
    if (!test_tables()) {
        return 1;
    }

    const lynx_internal::KernelTable* scalar_kt =
        lynx_internal::kernel_table_for_isa(LYNX_ISA_SCALAR);
    if (scalar_kt == nullptr || scalar_kt->isa != LYNX_ISA_SCALAR) {
        std::fprintf(stderr, "FAIL: missing SCALAR kernel table\n");
        return 2;
    }

    const LynxCpuIsa all_isas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON,
    };

    unsigned tested_count = 0u;
    for (const LynxCpuIsa isa : all_isas) {
        const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(isa);
        if (!lynx_internal::isa_is_supported(isa)) {
            if (kt != nullptr) {
                std::fprintf(stderr, "FAIL: unsupported ISA %s returned non-null table\n", isa_name(isa));
                return 3;
            }
            continue;
        }
        if (kt == nullptr || kt->isa != isa) {
            std::fprintf(stderr, "FAIL: supported ISA %s returned null/mismatched table\n", isa_name(isa));
            return 4;
        }
        if (!test_isa_tier(*kt, *scalar_kt)) {
            return 5;
        }
        ++tested_count;
    }

    const lynx_internal::KernelTable& active = lynx_internal::active_kernel_table();
    if (active.isa != lynx_internal::detect_host_isa()) {
        std::fprintf(stderr, "FAIL: active_kernel_table ISA mismatch\n");
        return 6;
    }
    if (lynx_internal::kernel_table_for_isa(LYNX_ISA_AUTO) != &active) {
        std::fprintf(stderr, "FAIL: LYNX_ISA_AUTO did not resolve to active table\n");
        return 7;
    }
    if (!test_dispatch_wrappers(*scalar_kt)) {
        std::fprintf(stderr, "FAIL: top-level dispatch wrappers mismatch\n");
        return 8;
    }

    std::printf(
        "test_a1_kernels (C++20): PASS (%u supported ISA tiers verified bit-exact vs scalar, active=%s, GF(2^8) 0x11D & GF(2^16) u^2+u+0x20)\n",
        tested_count, isa_name(active.isa));
    return 0;
}
