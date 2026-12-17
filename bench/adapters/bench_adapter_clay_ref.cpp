#include "lynx_bench_gf256.hpp"
#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_isal.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <string>
#include <vector>

namespace {

using namespace lynx_bench;

enum class ClayLayoutKind : uint32_t {
    LinearLsb = 1U,
    CephMsb = 2U,
    BalancedGray = 3U,
    HotGroup0 = 4U,
    FullDecodeControl = 5U
};

const char* layout_name(ClayLayoutKind kind) noexcept {
    switch (kind) {
        case ClayLayoutKind::LinearLsb:         return "clay_linear_lsb";
        case ClayLayoutKind::CephMsb:           return "ceph_clay_is_repair_msb";
        case ClayLayoutKind::BalancedGray:      return "clay_balanced_c4_c5";
        case ClayLayoutKind::HotGroup0:         return "clay_hot_group0";
        case ClayLayoutKind::FullDecodeControl: return "ceph_clay_full_decode";
    }
    return "unknown";
}

// Frozen 2-digit cyclic quaternary Gray code from ARCHITECTURE.md section 2.1.5.
constexpr std::array<uint32_t, 16U> kQuatGray2 = {
    0U, 1U, 5U, 6U, 10U, 11U, 15U, 12U,
    4U, 7U, 3U, 2U, 14U, 13U, 9U, 8U
};

// ============================================================================
// Ceph ErasureCodeClay (scalar_mds=isa, GF(2^8) 0x11D) + CLAY Layout Variants
// Backed by 512-bit Intel ISA-L ec_init_tables + ec_encode_data for BOTH the
// (k+m, k) MDS Cauchy layer and the (2, 2) PFT pair-coupling layer.
// ============================================================================
struct ClayRefCode {
    uint32_t k = 0U;
    uint32_t r = 0U; // q = r
    uint32_t n = 0U; // k + r
    uint32_t t = 0U;
    uint32_t n_mother = 0U; // q * t
    uint32_t k0 = 0U;       // q * (t - 1)
    uint32_t alpha = 0U;    // q^t
    std::vector<uint32_t> q_pow;
    std::vector<uint8_t> c_mat; // q x k0 normalized mother Cauchy matrix over GF(2^8) 0x11D
    const IsalEcEngine* isal = nullptr;
    Gf256Field gf;

    // Precomputed 512-bit ISA-L gftbls for MDS and PFT layers.
    std::vector<uint8_t> c_gftbls;
    std::array<uint8_t, 4U> pft_t2_mat{0x03U, 0x02U, 0x02U, 0x03U};
    std::array<uint8_t, 2U> pft_a_only_mat{0x03U, 0x02U};
    std::array<uint8_t, 2U> pft_b_only_mat{0x02U, 0x03U};
    std::array<uint8_t, 2U> pft_row0_mat{0x03U, 0x02U};
    std::array<uint8_t, 1U> pft_mul03_mat{0x03U};
    std::array<uint8_t, 1U> pft_mul02_mat{0x02U};
    std::array<uint8_t, 2U> pft_unpair02_mat{};
    std::array<uint8_t, 1U> pft_inv02_mat{};
    std::array<uint8_t, 2U> pft_unpair03_mat{};
    std::array<uint8_t, 1U> pft_inv03_mat{};

    std::vector<uint8_t> pft_t2_gftbls;
    std::vector<uint8_t> pft_a_only_gftbls;
    std::vector<uint8_t> pft_b_only_gftbls;
    std::vector<uint8_t> pft_row0_gftbls;
    std::vector<uint8_t> pft_mul03_gftbls;
    std::vector<uint8_t> pft_mul02_gftbls;
    std::vector<uint8_t> pft_unpair02_gftbls;
    std::vector<uint8_t> pft_inv02_gftbls;
    std::vector<uint8_t> pft_unpair03_gftbls;
    std::vector<uint8_t> pft_inv03_gftbls;

    // Per-group (g_star in 0 .. t-1) precomputed single-group MDS decode matrix (r x k0) + gftbls.
    std::vector<std::vector<uint8_t>> group_dec_mats;
    std::vector<std::vector<uint8_t>> group_dec_gftbls;

    // Reusable 64-byte-aligned scratch workspaces (zero heap allocations inside timed loops).
    mutable AlignedBuffer enc_b_buf_;
    mutable AlignedBuffer rep_b_slice_;
    mutable AlignedBuffer rep_solved_b_;
    mutable AlignedBuffer dec_a_work_;
    mutable AlignedBuffer dec_b_work_;

    static void ensure_scratch64(AlignedBuffer& buf, size_t need) {
        if (buf.size() < need) {
            if (!buf.allocate(std::max<size_t>(64U, need), 64U)) {
                std::abort();
            }
            std::memset(buf.data(), 0, buf.size());
        }
    }

    void preallocate_scratch(size_t sub_len) const {
        const size_t shard_len = static_cast<size_t>(alpha) * sub_len;
        const size_t full_work = static_cast<size_t>(n_mother) * shard_len;
        ensure_scratch64(enc_b_buf_, full_work);
        ensure_scratch64(rep_b_slice_, static_cast<size_t>(n_mother) * sub_len);
        ensure_scratch64(rep_solved_b_, static_cast<size_t>(r) * sub_len);
        ensure_scratch64(dec_a_work_, full_work);
        ensure_scratch64(dec_b_work_, full_work);
    }

    ClayRefCode(uint32_t k_in, uint32_t r_in)
        : k(k_in), r(r_in), n(k_in + r_in), isal(&global_isal_engine()), gf(0x11DU) {
        t = (n + r - 1U) / r;
        n_mother = r * t;
        k0 = r * (t - 1U);
        q_pow.resize(t + 1U, 1U);
        for (uint32_t i = 1U; i <= t; ++i) {
            q_pow[i] = q_pow[i - 1U] * r;
        }
        alpha = q_pow[t];

        // Mother normalized systematic Cauchy matrix over GF(2^8) 0x11D:
        // C[row, j] = (x_row * (k0 ^ y_j)) / (k0 * (x_row ^ y_j)), x_row = k0 + row, y_j = j.
        c_mat.assign(static_cast<size_t>(r) * static_cast<size_t>(k0), 0U);
        for (uint32_t row = 0U; row < r; ++row) {
            const uint8_t xr = static_cast<uint8_t>(k0 + row);
            for (uint32_t j = 0U; j < k0; ++j) {
                const uint8_t yj = static_cast<uint8_t>(j);
                const uint8_t num = gf.mul(xr, static_cast<uint8_t>(k0 ^ yj));
                const uint8_t den = gf.mul(static_cast<uint8_t>(k0), static_cast<uint8_t>(xr ^ yj));
                c_mat[static_cast<size_t>(row) * k0 + j] = gf.div(num, den);
            }
        }
        isal->init_tables(k0, r, c_mat.data(), c_gftbls);

        const uint8_t inv_02 = gf.inv(0x02U);
        const uint8_t inv_03 = gf.inv(0x03U);
        pft_unpair02_mat = {inv_02, gf.mul(inv_02, 0x03U)};
        pft_inv02_mat = {inv_02};
        pft_unpair03_mat = {inv_03, gf.mul(inv_03, 0x02U)};
        pft_inv03_mat = {inv_03};

        isal->init_tables(2U, 2U, pft_t2_mat.data(), pft_t2_gftbls);
        isal->init_tables(1U, 2U, pft_a_only_mat.data(), pft_a_only_gftbls);
        isal->init_tables(1U, 2U, pft_b_only_mat.data(), pft_b_only_gftbls);
        isal->init_tables(2U, 1U, pft_row0_mat.data(), pft_row0_gftbls);
        isal->init_tables(1U, 1U, pft_mul03_mat.data(), pft_mul03_gftbls);
        isal->init_tables(1U, 1U, pft_mul02_mat.data(), pft_mul02_gftbls);
        isal->init_tables(2U, 1U, pft_unpair02_mat.data(), pft_unpair02_gftbls);
        isal->init_tables(1U, 1U, pft_inv02_mat.data(), pft_inv02_gftbls);
        isal->init_tables(2U, 1U, pft_unpair03_mat.data(), pft_unpair03_gftbls);
        isal->init_tables(1U, 1U, pft_inv03_mat.data(), pft_inv03_gftbls);

        // Precompute per-group (g_star in 0 .. t-1) r x k0 MDS decode tables matching Ceph ErasureCodeIsa.
        group_dec_mats.resize(t);
        group_dec_gftbls.resize(t);
        for (uint32_t g_star = 0U; g_star < t; ++g_star) {
            if (g_star == t - 1U) {
                group_dec_mats[g_star] = c_mat;
                group_dec_gftbls[g_star] = c_gftbls;
                continue;
            }
            std::vector<uint8_t> h_sub(static_cast<size_t>(r) * r, 0U);
            for (uint32_t row = 0U; row < r; ++row) {
                for (uint32_t j = 0U; j < r; ++j) {
                    h_sub[static_cast<size_t>(row) * r + j] =
                        c_mat[static_cast<size_t>(row) * k0 + (g_star * r + j)];
                }
            }
            std::vector<uint8_t> h_inv;
            if (!gf.invert_matrix(h_sub, r, h_inv)) {
                std::fprintf(stderr, "[bench_adapter_clay_ref] FATAL: singular Clay Cauchy group block!\n");
                std::abort();
            }
            // Surviving coupled columns are [g != g_star for g in 0 .. t-1], total (t - 1) * r == k0 columns.
            std::vector<uint8_t> surv_h(static_cast<size_t>(r) * k0, 0U);
            uint32_t col = 0U;
            for (uint32_t g = 0U; g < t; ++g) {
                if (g == g_star) {
                    continue;
                }
                for (uint32_t j = 0U; j < r; ++j) {
                    for (uint32_t row = 0U; row < r; ++row) {
                        uint8_t hv = 0U;
                        if (g < t - 1U) {
                            hv = c_mat[static_cast<size_t>(row) * k0 + (g * r + j)];
                        } else {
                            hv = (j == row) ? 1U : 0U;
                        }
                        surv_h[static_cast<size_t>(row) * k0 + col] = hv;
                    }
                    ++col;
                }
            }
            std::vector<uint8_t>& m_dec = group_dec_mats[g_star];
            m_dec.assign(static_cast<size_t>(r) * k0, 0U);
            for (uint32_t j = 0U; j < r; ++j) {
                for (uint32_t c = 0U; c < k0; ++c) {
                    uint8_t acc = 0U;
                    for (uint32_t row = 0U; row < r; ++row) {
                        acc = static_cast<uint8_t>(
                            acc ^ gf.mul(h_inv[static_cast<size_t>(j) * r + row],
                                         surv_h[static_cast<size_t>(row) * k0 + c]));
                    }
                    m_dec[static_cast<size_t>(j) * k0 + c] = acc;
                }
            }
            isal->init_tables(k0, r, m_dec.data(), group_dec_gftbls[g_star]);
        }
    }

    uint32_t digit(uint32_t z, uint32_t g) const noexcept {
        return (z / q_pow[g]) % r;
    }

    uint32_t set_digit(uint32_t z, uint32_t g, uint32_t u) const noexcept {
        const uint32_t old_d = digit(z, g);
        return static_cast<uint32_t>(static_cast<int64_t>(z) +
                                     (static_cast<int64_t>(u) - static_cast<int64_t>(old_d)) *
                                         static_cast<int64_t>(q_pow[g]));
    }

    uint32_t ext_to_mother(uint32_t ext_node) const noexcept {
        return (ext_node < k) ? ext_node : (k0 + (ext_node - k));
    }

    bool is_real_mother(uint32_t m_node) const noexcept {
        return (m_node < k) || (m_node >= k0 && m_node < n_mother);
    }

    uint32_t mother_to_ext(uint32_t m_node) const noexcept {
        return (m_node < k) ? m_node : (k + (m_node - k0));
    }

    // Build physical slot permutation pi[logical_z] -> physical_slot.
    std::vector<uint32_t> build_layout_perm(ClayLayoutKind kind) const {
        std::vector<uint32_t> pi(alpha, 0U);
        if (kind == ClayLayoutKind::LinearLsb || kind == ClayLayoutKind::FullDecodeControl) {
            for (uint32_t z = 0U; z < alpha; ++z) {
                pi[z] = z;
            }
            return pi;
        }
        if (kind == ClayLayoutKind::CephMsb) {
            // Ceph v19.2.3 reverses base-q digit significance (group 0 is MSB, group t-1 is LSB).
            for (uint32_t z = 0U; z < alpha; ++z) {
                uint32_t rev = 0U;
                for (uint32_t g = 0U; g < t; ++g) {
                    rev = rev * r + digit(z, g);
                }
                pi[z] = rev;
            }
            return pi;
        }
        if (kind == ClayLayoutKind::HotGroup0) {
            // Swap digit 0 with MSB digit t-1 so group 0 enjoys 1 contiguous extent.
            for (uint32_t z = 0U; z < alpha; ++z) {
                const uint32_t d0 = digit(z, 0U);
                const uint32_t dt = digit(z, t - 1U);
                uint32_t pz = set_digit(z, 0U, dt);
                pz = set_digit(pz, t - 1U, d0);
                pi[z] = pz;
            }
            return pi;
        }
        if (kind == ClayLayoutKind::BalancedGray && r == 4U && (t == 4U || t == 5U)) {
            // Frozen C4 (alpha=256) and C5 (alpha=1024) quaternary Gray schedules (ARCHITECTURE.md 2.1.5).
            std::vector<uint32_t> c4_order;
            c4_order.reserve(256U);
            uint32_t i0 = 0U;
            uint32_t i1 = 0U;
            for (uint32_t cyc = 0U; cyc < 16U; ++cyc) {
                for (uint32_t step = 0U; step < 16U; ++step) {
                    const uint32_t z256 = kQuatGray2[i0] + 16U * kQuatGray2[i1];
                    c4_order.push_back(z256);
                    if (step < 9U) {
                        i0 = (i0 + 1U) & 15U;
                    } else {
                        i1 = (i1 + 1U) & 15U;
                    }
                }
            }
            if (t == 4U) {
                for (uint32_t slot = 0U; slot < 256U; ++slot) {
                    pi[c4_order[slot]] = slot;
                }
                return pi;
            }
            uint32_t k_idx = 0U;
            uint32_t d4 = 0U;
            for (uint32_t slot = 0U; slot < 1024U; ++slot) {
                const uint32_t z1024 = c4_order[k_idx] + 256U * d4;
                pi[z1024] = slot;
                if ((slot & 3U) < 3U) {
                    k_idx = (k_idx + 1U) & 255U;
                } else {
                    d4 = (d4 + 1U) & 3U;
                }
            }
            return pi;
        }
        for (uint32_t z = 0U; z < alpha; ++z) {
            pi[z] = z;
        }
        return pi;
    }

    static inline uint8_t xtime_0x11d(uint8_t s) noexcept {
        return static_cast<uint8_t>((static_cast<uint8_t>(s << 1U)) ^ ((s & 0x80U) != 0U ? 0x1DU : 0x00U));
    }

    // Optimal 1-multiply single-pass PFT pair coupling T2 = [[0x03, 0x02], [0x02, 0x03]] over GF(2^8) 0x11D:
    //   s = a ^ b,  t = 0x02 * s,  a_out = a ^ t,  b_out = b ^ t  (alias-safe in-place or out-of-place).
    inline void couple_pair(
        const uint8_t* a_in,
        const uint8_t* b_in,
        uint8_t* a_out,
        uint8_t* b_out,
        size_t len) const noexcept {
        if (a_in == nullptr && b_in == nullptr) {
            std::memset(a_out, 0, len);
            std::memset(b_out, 0, len);
            return;
        }
        if (a_in != nullptr && b_in != nullptr) {
            size_t i = 0U;
#if defined(__AVX512BW__) && defined(__AVX512F__)
            const __m512i k1d = _mm512_set1_epi8(0x1D);
            const __m512i kzero = _mm512_setzero_si512();
            for (; i + 64U <= len; i += 64U) {
                const __m512i va = _mm512_loadu_si512(a_in + i);
                const __m512i vb = _mm512_loadu_si512(b_in + i);
                const __m512i vs = _mm512_xor_si512(va, vb);
                const __mmask64 m = _mm512_cmpgt_epi8_mask(kzero, vs);
                const __m512i v2 = _mm512_add_epi8(vs, vs);
                const __m512i vt = _mm512_xor_si512(v2, _mm512_maskz_mov_epi8(m, k1d));
                _mm512_storeu_si512(a_out + i, _mm512_xor_si512(va, vt));
                _mm512_storeu_si512(b_out + i, _mm512_xor_si512(vb, vt));
            }
#elif defined(__AVX2__)
            const __m256i k1d = _mm256_set1_epi8(0x1D);
            const __m256i kzero = _mm256_setzero_si256();
            for (; i + 32U <= len; i += 32U) {
                const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_in + i));
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_in + i));
                const __m256i vs = _mm256_xor_si256(va, vb);
                const __m256i m = _mm256_cmpgt_epi8(kzero, vs);
                const __m256i vt = _mm256_xor_si256(_mm256_add_epi8(vs, vs), _mm256_and_si256(m, k1d));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(a_out + i), _mm256_xor_si256(va, vt));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b_out + i), _mm256_xor_si256(vb, vt));
            }
#elif defined(__aarch64__)
            const uint8x16_t k1d = vdupq_n_u8(0x1DU);
            for (; i + 16U <= len; i += 16U) {
                const uint8x16_t va = vld1q_u8(a_in + i);
                const uint8x16_t vb = vld1q_u8(b_in + i);
                const uint8x16_t vs = veorq_u8(va, vb);
                const uint8x16_t m = vreinterpretq_u8_s8(vcltzq_s8(vreinterpretq_s8_u8(vs)));
                const uint8x16_t vt = veorq_u8(vaddq_u8(vs, vs), vandq_u8(m, k1d));
                vst1q_u8(a_out + i, veorq_u8(va, vt));
                vst1q_u8(b_out + i, veorq_u8(vb, vt));
            }
#endif
            for (; i < len; ++i) {
                const uint8_t a = a_in[i];
                const uint8_t b = b_in[i];
                const uint8_t t_v = xtime_0x11d(static_cast<uint8_t>(a ^ b));
                a_out[i] = static_cast<uint8_t>(a ^ t_v);
                b_out[i] = static_cast<uint8_t>(b ^ t_v);
            }
            return;
        }
        const uint8_t* src = (a_in != nullptr) ? a_in : b_in;
        uint8_t* d_three = (a_in != nullptr) ? a_out : b_out;
        uint8_t* d_two   = (a_in != nullptr) ? b_out : a_out;
        for (size_t i = 0U; i < len; ++i) {
            const uint8_t v = src[i];
            const uint8_t t_v = xtime_0x11d(v);
            d_three[i] = static_cast<uint8_t>(v ^ t_v);
            d_two[i]   = t_v;
        }
    }

    // Optimal 1-multiply single-pass PFT coupling dst = 0x03 * a_in + 0x02 * b_in = a_in ^ 0x02 * (a_in ^ b_in).
    inline void couple_single(
        const uint8_t* a_in,
        const uint8_t* b_in,
        uint8_t* dst,
        size_t len) const noexcept {
        if (a_in == nullptr && b_in == nullptr) {
            std::memset(dst, 0, len);
            return;
        }
        if (a_in != nullptr && b_in != nullptr) {
            size_t i = 0U;
#if defined(__AVX512BW__) && defined(__AVX512F__)
            const __m512i k1d = _mm512_set1_epi8(0x1D);
            const __m512i kzero = _mm512_setzero_si512();
            for (; i + 64U <= len; i += 64U) {
                const __m512i va = _mm512_loadu_si512(a_in + i);
                const __m512i vb = _mm512_loadu_si512(b_in + i);
                const __m512i vs = _mm512_xor_si512(va, vb);
                const __mmask64 m = _mm512_cmpgt_epi8_mask(kzero, vs);
                const __m512i v2 = _mm512_add_epi8(vs, vs);
                const __m512i vt = _mm512_xor_si512(v2, _mm512_maskz_mov_epi8(m, k1d));
                _mm512_storeu_si512(dst + i, _mm512_xor_si512(va, vt));
            }
#elif defined(__AVX2__)
            const __m256i k1d = _mm256_set1_epi8(0x1D);
            const __m256i kzero = _mm256_setzero_si256();
            for (; i + 32U <= len; i += 32U) {
                const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_in + i));
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_in + i));
                const __m256i vs = _mm256_xor_si256(va, vb);
                const __m256i m = _mm256_cmpgt_epi8(kzero, vs);
                const __m256i vt = _mm256_xor_si256(_mm256_add_epi8(vs, vs), _mm256_and_si256(m, k1d));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(va, vt));
            }
#elif defined(__aarch64__)
            const uint8x16_t k1d = vdupq_n_u8(0x1DU);
            for (; i + 16U <= len; i += 16U) {
                const uint8x16_t va = vld1q_u8(a_in + i);
                const uint8x16_t vb = vld1q_u8(b_in + i);
                const uint8x16_t vs = veorq_u8(va, vb);
                const uint8x16_t m = vreinterpretq_u8_s8(vcltzq_s8(vreinterpretq_s8_u8(vs)));
                const uint8x16_t vt = veorq_u8(vaddq_u8(vs, vs), vandq_u8(m, k1d));
                vst1q_u8(dst + i, veorq_u8(va, vt));
            }
#endif
            for (; i < len; ++i) {
                const uint8_t a = a_in[i];
                const uint8_t b = b_in[i];
                dst[i] = static_cast<uint8_t>(a ^ xtime_0x11d(static_cast<uint8_t>(a ^ b)));
            }
            return;
        }
        if (a_in != nullptr) {
            for (size_t i = 0U; i < len; ++i) {
                const uint8_t a = a_in[i];
                dst[i] = static_cast<uint8_t>(a ^ xtime_0x11d(a));
            }
        } else {
            for (size_t i = 0U; i < len; ++i) {
                dst[i] = xtime_0x11d(b_in[i]);
            }
        }
    }

    // Systematic encode: data_in[0..k-1] -> parity_out[0..r-1], stored in layout permutation pi.
    void encode(
        const std::vector<const uint8_t*>& data_in,
        const std::vector<uint8_t*>& parity_out,
        const std::vector<uint32_t>& pi,
        size_t sub_len) const {
        const size_t shard_len = static_cast<size_t>(alpha) * sub_len;
        const size_t need_b = static_cast<size_t>(n_mother) * shard_len;
        ensure_scratch64(enc_b_buf_, need_b);

        auto b_ptr = [&](uint32_t m_node, uint32_t z) -> uint8_t* {
            return enc_b_buf_.data() + (static_cast<size_t>(m_node) * alpha + z) * sub_len;
        };
        auto a_data_ptr = [&](uint32_t m_node, uint32_t z) -> const uint8_t* {
            if (m_node >= k) {
                return nullptr; // virtual shortened zero
            }
            return data_in[m_node] + static_cast<size_t>(pi[z]) * sub_len;
        };

        // Step 1: PFT couple data groups g = 0 .. t-2 via 512-bit ISA-L.
        for (uint32_t g = 0U; g < t - 1U; ++g) {
            for (uint32_t z = 0U; z < alpha; ++z) {
                const uint32_t zg = digit(z, g);
                {
                    const uint32_t m_node = g * r + zg;
                    const uint8_t* src = a_data_ptr(m_node, z);
                    uint8_t* dst = b_ptr(m_node, z);
                    if (src != nullptr) {
                        std::memcpy(dst, src, sub_len);
                    } else {
                        std::memset(dst, 0, sub_len);
                    }
                }
                for (uint32_t j = 0U; j < zg; ++j) {
                    const uint32_t m_a = g * r + j;
                    const uint32_t m_b = g * r + zg;
                    const uint32_t z_p = set_digit(z, g, j);
                    couple_pair(a_data_ptr(m_a, z), a_data_ptr(m_b, z_p), b_ptr(m_a, z), b_ptr(m_b, z_p), sub_len);
                }
            }
        }

        // Step 2: MDS Cauchy parity generation on each plane z via 512-bit ISA-L ec_encode_data.
        const uint8_t* mds_srcs[IsalEcEngine::kMaxStackInputs];
        uint8_t* mds_dsts[IsalEcEngine::kMaxStackOutputs];
        for (uint32_t z = 0U; z < alpha; ++z) {
            for (uint32_t j = 0U; j < k0; ++j) {
                mds_srcs[j] = b_ptr(j, z);
            }
            for (uint32_t row = 0U; row < r; ++row) {
                mds_dsts[row] = b_ptr(k0 + row, z);
            }
            isal->encode_matrix(sub_len, k0, r, c_mat.data(), c_gftbls.data(), mds_srcs, mds_dsts);
        }

        // Step 3: PFT uncouple parity group t-1 into physical layout slots pi[z] via 512-bit ISA-L.
        const uint32_t pg = t - 1U;
        for (uint32_t z = 0U; z < alpha; ++z) {
            const uint32_t zp = digit(z, pg);
            std::memcpy(
                parity_out[zp] + static_cast<size_t>(pi[z]) * sub_len,
                b_ptr(k0 + zp, z),
                sub_len);
            for (uint32_t j = 0U; j < zp; ++j) {
                const uint32_t z_p = set_digit(z, pg, j);
                couple_pair(
                    b_ptr(k0 + j, z),
                    b_ptr(k0 + zp, z_p),
                    parity_out[j] + static_cast<size_t>(pi[z]) * sub_len,
                    parity_out[zp] + static_cast<size_t>(pi[z_p]) * sub_len,
                    sub_len);
            }
        }
    }

    // Build exact per-helper logical intervals for repairing target ext_target.
    TargetRepairIoSummary plan_single_repair_io(
        uint32_t ext_target,
        ClayLayoutKind kind,
        const std::vector<uint32_t>& pi,
        uint64_t sub_len,
        uint32_t sector_bytes = 4096U,
        uint64_t base_offset_bytes = 0ULL,
        uint64_t max_gap_bytes = 0ULL,
        uint64_t max_transfer_bytes = 131072ULL) const {
        TargetRepairIoSummary summary{};
        summary.target_node = ext_target;
        summary.is_parity = (ext_target >= k);
        const uint32_t m_target = ext_target < k ? ext_target : (k0 + (ext_target - k));
        const uint32_t g_star = m_target / r;
        const uint32_t u_star = m_target % r;

        std::vector<ByteInterval> helper_ivs;
        if (kind == ClayLayoutKind::FullDecodeControl) {
            helper_ivs.push_back(ByteInterval{0ULL, static_cast<uint64_t>(alpha) * sub_len});
        } else {
            helper_ivs.reserve(alpha / r);
            for (uint32_t z = 0U; z < alpha; ++z) {
                if (digit(z, g_star) == u_star) {
                    helper_ivs.push_back(ByteInterval{static_cast<uint64_t>(pi[z]) * sub_len, sub_len});
                }
            }
        }

        const uint32_t helper_budget = n - 1U;
        uint32_t added = 0U;
        for (uint32_t h = 0U; h < n && added < helper_budget; ++h) {
            if (h == ext_target) {
                continue;
            }
            const HelperIoStats hst = compute_helper_io_stats(
                h, helper_ivs, sector_bytes, base_offset_bytes, max_gap_bytes, max_transfer_bytes);
            summary.helpers.push_back(hst);
            summary.logical_bytes += hst.logical_bytes;
            summary.sector_4k_bytes += hst.sector_4k_bytes;
            summary.coalesced_bytes += hst.coalesced_bytes;
            summary.overread_bytes += hst.overread_bytes;
            summary.max_logical_runs = std::max(summary.max_logical_runs, hst.logical_runs);
            summary.max_extents_exact = std::max(summary.max_extents_exact, hst.extents_exact);
            summary.max_extents_coalesced = std::max(summary.max_extents_coalesced, hst.extents_coalesced);
            summary.total_extents_coalesced += hst.extents_coalesced;
            summary.total_nvme_split_cmds += hst.nvme_split_cmds;
            ++added;
        }
        summary.helper_count = added;
        return summary;
    }

    // Exact Dimakis single-node partial repair via 512-bit Intel ISA-L:
    // helper_slices[ext_node][z] MUST be nullptr for every z with digit(z, g_star) != u_star!
    bool validate_helper_slices(
        uint32_t ext_target,
        const std::vector<std::vector<const uint8_t*>>& helper_slices) const {
        if (helper_slices.size() != n) {
            return false;
        }
        const uint32_t m_target = ext_to_mother(ext_target);
        const uint32_t g_star = m_target / r;
        const uint32_t u_star = m_target % r;
        for (uint32_t en = 0U; en < n; ++en) {
            if (helper_slices[en].size() != alpha) {
                return false;
            }
            for (uint32_t z = 0U; z < alpha; ++z) {
                if (en == ext_target || digit(z, g_star) != u_star) {
                    if (helper_slices[en][z] != nullptr) {
                        return false;
                    }
                } else if (helper_slices[en][z] == nullptr) {
                    return false;
                }
            }
        }
        return true;
    }

    bool repair_single_from_slices(
        uint32_t ext_target,
        const std::vector<std::vector<const uint8_t*>>& helper_slices,
        uint8_t* out_shard,
        const std::vector<uint32_t>& pi,
        size_t sub_len,
        bool check_slices = false) const {
        if (helper_slices.size() != n) {
            return false;
        }
        if (check_slices && !validate_helper_slices(ext_target, helper_slices)) {
            return false;
        }
        const uint32_t m_target = ext_to_mother(ext_target);
        const uint32_t g_star = m_target / r;
        const uint32_t u_star = m_target % r;

        const size_t need_bs = static_cast<size_t>(n_mother) * sub_len;
        const size_t need_sb = static_cast<size_t>(r) * sub_len;
        ensure_scratch64(rep_b_slice_, need_bs);
        ensure_scratch64(rep_solved_b_, need_sb);

        auto get_slice_ptr = [&](uint32_t m_node, uint32_t z) -> const uint8_t* {
            if (!is_real_mother(m_node)) {
                return nullptr;
            }
            const uint32_t en = mother_to_ext(m_node);
            if (en == ext_target) {
                return nullptr;
            }
            return helper_slices[en][z];
        };

        const uint8_t* surv_ptrs[IsalEcEngine::kMaxStackInputs];
        uint8_t* solved_ptrs[IsalEcEngine::kMaxStackOutputs];
        for (uint32_t j = 0U; j < r; ++j) {
            solved_ptrs[j] = rep_solved_b_.data() + static_cast<size_t>(j) * sub_len;
        }

        // Iterate over all alpha / r repair planes z with digit(z, g_star) == u_star.
        for (uint32_t z = 0U; z < alpha; ++z) {
            if (digit(z, g_star) != u_star) {
                continue;
            }
            uint32_t s_col = 0U;
            for (uint32_t g = 0U; g < t; ++g) {
                if (g == g_star) {
                    continue;
                }
                const uint32_t zg = digit(z, g);
                // When both j and zg are real/non-shortened, couple unordered pairs (j < zg) in 1 ISA-L call!
                {
                    const uint32_t m_fixed = g * r + zg;
                    uint8_t* dst_fixed = rep_b_slice_.data() + static_cast<size_t>(m_fixed) * sub_len;
                    const uint8_t* src_fixed = get_slice_ptr(m_fixed, z);
                    if (src_fixed != nullptr) {
                        std::memcpy(dst_fixed, src_fixed, sub_len);
                    } else {
                        std::memset(dst_fixed, 0, sub_len);
                    }
                }
                for (uint32_t j = 0U; j < r; ++j) {
                    const uint32_t m_a = g * r + j;
                    uint8_t* dst = rep_b_slice_.data() + static_cast<size_t>(m_a) * sub_len;
                    if (j != zg) {
                        const uint32_t m_b = g * r + zg;
                        const uint32_t z_p = set_digit(z, g, j);
                        couple_single(get_slice_ptr(m_a, z), get_slice_ptr(m_b, z_p), dst, sub_len);
                    }
                    surv_ptrs[s_col++] = dst;
                }
            }

            // Solve all r coupled unknowns B[g_star*r + j, z] in 1 precomputed 512-bit ISA-L call.
            isal->encode_matrix(
                sub_len,
                k0,
                r,
                group_dec_mats[g_star].data(),
                group_dec_gftbls[g_star].data(),
                surv_ptrs,
                solved_ptrs);

            // Recover A[g_star, u_star, z] directly, and A[g_star, u_star, z[g_star<-j]] via 1-pass ISA-L uncoupling.
            std::memcpy(
                out_shard + static_cast<size_t>(pi[z]) * sub_len,
                solved_ptrs[u_star],
                sub_len);
            for (uint32_t j = 0U; j < r; ++j) {
                if (j == u_star) {
                    continue;
                }
                const uint32_t z_p = set_digit(z, g_star, j);
                const uint8_t* a_helper = get_slice_ptr(g_star * r + j, z);
                uint8_t* out_dst = out_shard + static_cast<size_t>(pi[z_p]) * sub_len;
                uint8_t* d_one[1] = {out_dst};
                if (a_helper != nullptr) {
                    const uint8_t* s_two[2] = {solved_ptrs[j], a_helper};
                    isal->encode_matrix(
                        sub_len, 2U, 1U, pft_unpair02_mat.data(), pft_unpair02_gftbls.data(), s_two, d_one);
                } else {
                    const uint8_t* s_one[1] = {solved_ptrs[j]};
                    isal->encode_matrix(
                        sub_len, 1U, 1U, pft_inv02_mat.data(), pft_inv02_gftbls.data(), s_one, d_one);
                }
            }
        }
        return true;
    }

    // Score-ordered arbitrary-R MDS erasure decode (|E| <= r) via 512-bit Intel ISA-L.
    bool decode_erasures(
        const std::vector<const uint8_t*>& in_shards,
        const std::vector<uint32_t>& erased_ext,
        const std::vector<uint8_t*>& out_shards,
        const std::vector<uint32_t>& pi,
        size_t sub_len) const {
        if (erased_ext.empty() || erased_ext.size() > r) {
            return false;
        }
        std::vector<uint8_t> is_erased_m(n_mother, 0U);
        std::vector<uint32_t> erased_m;
        erased_m.reserve(erased_ext.size());
        for (uint32_t en : erased_ext) {
            const uint32_t mn = ext_to_mother(en);
            is_erased_m[mn] = 1U;
            erased_m.push_back(mn);
        }

        const size_t shard_len = static_cast<size_t>(alpha) * sub_len;
        const size_t need_work = static_cast<size_t>(n_mother) * shard_len;
        ensure_scratch64(dec_a_work_, need_work);
        ensure_scratch64(dec_b_work_, need_work);

        auto a_ptr = [&](uint32_t mn, uint32_t z) -> uint8_t* {
            return dec_a_work_.data() + (static_cast<size_t>(mn) * alpha + z) * sub_len;
        };
        auto b_ptr = [&](uint32_t mn, uint32_t z) -> uint8_t* {
            return dec_b_work_.data() + (static_cast<size_t>(mn) * alpha + z) * sub_len;
        };

        for (uint32_t mn = 0U; mn < n_mother; ++mn) {
            if (!is_real_mother(mn)) {
                std::memset(a_ptr(mn, 0U), 0, shard_len);
            }
        }
        for (uint32_t en = 0U; en < n; ++en) {
            const uint32_t mn = ext_to_mother(en);
            if (!is_erased_m[mn] && in_shards[en] != nullptr) {
                for (uint32_t z = 0U; z < alpha; ++z) {
                    std::memcpy(a_ptr(mn, z), in_shards[en] + static_cast<size_t>(pi[z]) * sub_len, sub_len);
                }
            }
        }

        std::vector<uint32_t> u_d;
        std::vector<uint32_t> u_p;
        std::vector<uint8_t> parity_erased(r, 0U);
        for (uint32_t mn : erased_m) {
            if (mn < k0) {
                u_d.push_back(mn);
            } else {
                u_p.push_back(mn - k0);
                parity_erased[mn - k0] = 1U;
            }
        }
        std::vector<uint32_t> surv_d_cols;
        for (uint32_t j = 0U; j < k0; ++j) {
            if (!is_erased_m[j]) {
                surv_d_cols.push_back(j);
            }
        }
        std::vector<uint32_t> surv_p_rows;
        for (uint32_t row = 0U; row < r && surv_p_rows.size() < u_d.size(); ++row) {
            if (!parity_erased[row]) {
                surv_p_rows.push_back(row);
            }
        }
        if (surv_p_rows.size() != u_d.size()) {
            return false;
        }

        // Precompute fused MDS data-unknown solve gftbls ONCE outside the alpha-plane loop!
        const uint32_t a_cnt = static_cast<uint32_t>(u_d.size());
        const uint32_t s_in_cnt = static_cast<uint32_t>(surv_d_cols.size() + surv_p_rows.size()); // == k0
        std::vector<uint8_t> ud_mat;
        std::vector<uint8_t> ud_gftbls;
        if (a_cnt > 0U) {
            std::vector<uint8_t> c_sub(static_cast<size_t>(a_cnt) * a_cnt, 0U);
            for (uint32_t ri = 0U; ri < a_cnt; ++ri) {
                for (uint32_t ci = 0U; ci < a_cnt; ++ci) {
                    c_sub[static_cast<size_t>(ri) * a_cnt + ci] =
                        c_mat[static_cast<size_t>(surv_p_rows[ri]) * k0 + u_d[ci]];
                }
            }
            std::vector<uint8_t> c_inv;
            if (!gf.invert_matrix(c_sub, a_cnt, c_inv)) {
                return false;
            }
            ud_mat.assign(static_cast<size_t>(a_cnt) * s_in_cnt, 0U);
            for (uint32_t ci = 0U; ci < a_cnt; ++ci) {
                for (size_t sj = 0U; sj < surv_d_cols.size(); ++sj) {
                    uint8_t acc = 0U;
                    for (uint32_t ri = 0U; ri < a_cnt; ++ri) {
                        const uint8_t c_rj = c_mat[static_cast<size_t>(surv_p_rows[ri]) * k0 + surv_d_cols[sj]];
                        acc = static_cast<uint8_t>(acc ^ gf.mul(c_inv[static_cast<size_t>(ci) * a_cnt + ri], c_rj));
                    }
                    ud_mat[static_cast<size_t>(ci) * s_in_cnt + sj] = acc;
                }
                for (uint32_t ri = 0U; ri < a_cnt; ++ri) {
                    ud_mat[static_cast<size_t>(ci) * s_in_cnt + surv_d_cols.size() + ri] =
                        c_inv[static_cast<size_t>(ci) * a_cnt + ri];
                }
            }
            isal->init_tables(s_in_cnt, a_cnt, ud_mat.data(), ud_gftbls);
        }

        // Precompute erased-parity MDS gftbls ONCE outside the alpha-plane loop!
        const uint32_t p_cnt = static_cast<uint32_t>(u_p.size());
        std::vector<uint8_t> up_mat;
        std::vector<uint8_t> up_gftbls;
        if (p_cnt > 0U) {
            up_mat.assign(static_cast<size_t>(p_cnt) * k0, 0U);
            for (uint32_t pi_idx = 0U; pi_idx < p_cnt; ++pi_idx) {
                std::memcpy(
                    up_mat.data() + static_cast<size_t>(pi_idx) * k0,
                    c_mat.data() + static_cast<size_t>(u_p[pi_idx]) * k0,
                    k0);
            }
            isal->init_tables(k0, p_cnt, up_mat.data(), up_gftbls);
        }

        const size_t max_score = erased_m.size();
        std::vector<std::vector<uint32_t>> score_buckets(max_score + 1U);
        for (uint32_t z = 0U; z < alpha; ++z) {
            size_t sc = 0U;
            for (uint32_t mn : erased_m) {
                if (digit(z, mn / r) == (mn % r)) {
                    ++sc;
                }
            }
            score_buckets[sc].push_back(z);
        }

        const uint8_t* mds_srcs[IsalEcEngine::kMaxStackInputs];
        uint8_t* mds_dsts[IsalEcEngine::kMaxStackOutputs];

        for (size_t sc = 0U; sc <= max_score; ++sc) {
            for (uint32_t z : score_buckets[sc]) {
                for (uint32_t mn = 0U; mn < n_mother; ++mn) {
                    if (is_erased_m[mn]) {
                        continue;
                    }
                    const uint32_t g = mn / r;
                    const uint32_t j = mn % r;
                    const uint32_t zg = digit(z, g);
                    if (zg == j) {
                        std::memcpy(b_ptr(mn, z), a_ptr(mn, z), sub_len);
                    } else {
                        const uint32_t comp_m = g * r + zg;
                        const uint32_t z_p = set_digit(z, g, j);
                        couple_single(a_ptr(mn, z), a_ptr(comp_m, z_p), b_ptr(mn, z), sub_len);
                    }
                }

                if (a_cnt > 0U) {
                    uint32_t col = 0U;
                    for (uint32_t sj : surv_d_cols) {
                        mds_srcs[col++] = b_ptr(sj, z);
                    }
                    for (uint32_t row : surv_p_rows) {
                        mds_srcs[col++] = b_ptr(k0 + row, z);
                    }
                    for (uint32_t ci = 0U; ci < a_cnt; ++ci) {
                        mds_dsts[ci] = b_ptr(u_d[ci], z);
                    }
                    isal->encode_matrix(sub_len, s_in_cnt, a_cnt, ud_mat.data(), ud_gftbls.data(), mds_srcs, mds_dsts);
                }

                if (p_cnt > 0U) {
                    for (uint32_t j = 0U; j < k0; ++j) {
                        mds_srcs[j] = b_ptr(j, z);
                    }
                    for (uint32_t pi_idx = 0U; pi_idx < p_cnt; ++pi_idx) {
                        mds_dsts[pi_idx] = b_ptr(k0 + u_p[pi_idx], z);
                    }
                    isal->encode_matrix(sub_len, k0, p_cnt, up_mat.data(), up_gftbls.data(), mds_srcs, mds_dsts);
                }
            }

            // Phase 2: PFT uncouple all erased nodes on planes in bucket sc via 512-bit ISA-L.
            for (uint32_t z : score_buckets[sc]) {
                for (uint32_t mn : erased_m) {
                    const uint32_t g = mn / r;
                    const uint32_t j = mn % r;
                    const uint32_t zg = digit(z, g);
                    if (zg == j) {
                        std::memcpy(a_ptr(mn, z), b_ptr(mn, z), sub_len);
                    } else {
                        const uint32_t comp_m = g * r + zg;
                        const uint32_t z_p = set_digit(z, g, j);
                        if (!is_erased_m[comp_m]) {
                            const uint8_t* s_two[2] = {b_ptr(mn, z), a_ptr(comp_m, z_p)};
                            uint8_t* d_one[1] = {a_ptr(mn, z)};
                            isal->encode_matrix(
                                sub_len, 2U, 1U, pft_unpair03_mat.data(), pft_unpair03_gftbls.data(), s_two, d_one);
                        } else if (j < zg) {
                            couple_pair(b_ptr(mn, z), b_ptr(comp_m, z_p), a_ptr(mn, z), a_ptr(comp_m, z_p), sub_len);
                        }
                    }
                }
            }
        }

        for (size_t idx = 0U; idx < erased_ext.size(); ++idx) {
            const uint32_t mn = ext_to_mother(erased_ext[idx]);
            for (uint32_t z = 0U; z < alpha; ++z) {
                std::memcpy(out_shards[idx] + static_cast<size_t>(pi[z]) * sub_len, a_ptr(mn, z), sub_len);
            }
        }
        return true;
    }
};

// Verify 10+4 shortened 14-byte golden delta vector over GF(2^8)(0x11D) AND
// bit-exact equivalence between 512-bit ISA-L ClayRefCode and independent scalar 0x11D.
bool verify_frozen_10_4_delta_golden() {
    ClayRefCode code(10U, 4U);
    const std::vector<uint32_t> pi = code.build_layout_perm(ClayLayoutKind::LinearLsb);
    const size_t sub_len = 1U;
    std::vector<std::vector<uint8_t>> d_bufs(10U, std::vector<uint8_t>(256U, 0U));
    std::vector<std::vector<uint8_t>> p_bufs(4U, std::vector<uint8_t>(256U, 0U));
    d_bufs[8][32] = 0x01U;

    std::vector<const uint8_t*> d_ptrs(10U);
    std::vector<uint8_t*> p_ptrs(4U);
    for (size_t i = 0U; i < 10U; ++i) {
        d_ptrs[i] = d_bufs[i].data();
    }
    for (size_t i = 0U; i < 4U; ++i) {
        p_ptrs[i] = p_bufs[i].data();
    }
    code.encode(d_ptrs, p_ptrs, pi, sub_len);

    // Exact 14 nonzero entries and 1010 zero entries under GF(2^8)(0x11D).
    const std::array<std::array<uint32_t, 3U>, 14U> expected = {{
        {0U, 32U, 0x03U}, {1U, 32U, 0xF0U}, {2U, 32U, 0x07U}, {3U, 32U, 0xD5U},
        {0U, 96U, 0xA0U}, {0U, 160U, 0xF1U}, {0U, 224U, 0x6DU},
        {0U, 0U, 0x02U},  {1U, 0U, 0x6EU},  {2U, 0U, 0x8AU},  {3U, 0U, 0x05U},
        {0U, 64U, 0xBFU}, {0U, 128U, 0x07U}, {0U, 192U, 0x06U}
    }};

    size_t nonzero_cnt = 0U;
    for (uint32_t p = 0U; p < 4U; ++p) {
        for (uint32_t z = 0U; z < 256U; ++z) {
            if (p_bufs[p][z] != 0U) {
                ++nonzero_cnt;
            }
        }
    }
    if (nonzero_cnt != 14U) {
        std::fprintf(stderr, "[bench_adapter_clay_ref] 10+4 golden delta expected 14 nonzeros, got %zu\n", nonzero_cnt);
        return false;
    }
    for (const auto& e : expected) {
        const uint8_t got = p_bufs[e[0]][e[1]];
        if (got != static_cast<uint8_t>(e[2])) {
            std::fprintf(stderr, "[bench_adapter_clay_ref] 10+4 golden mismatch at P%u[z=%u]: got 0x%02x exp 0x%02x\n",
                         e[0], e[1], got, e[2]);
            return false;
        }
    }

    // Also verify 128B subpacket encode bit-exactness against independent scalar 0x11D reference.
    constexpr size_t kSubCheck = 128U;
    constexpr size_t kShardCheck = 256U * kSubCheck;
    std::vector<std::vector<uint8_t>> d128(10U, std::vector<uint8_t>(kShardCheck, 0U));
    std::vector<std::vector<uint8_t>> p_isal(4U, std::vector<uint8_t>(kShardCheck, 0U));
    std::vector<std::vector<uint8_t>> p_scal(4U, std::vector<uint8_t>(kShardCheck, 0U));
    for (uint32_t i = 0U; i < 10U; ++i) {
        fill_deterministic_payload(d128[i].data(), kShardCheck, kMasterSeed, kStreamPayloadFill, 9100ULL + i);
        d_ptrs[i] = d128[i].data();
    }
    for (uint32_t j = 0U; j < 4U; ++j) {
        p_ptrs[j] = p_isal[j].data();
    }
    code.encode(d_ptrs, p_ptrs, pi, kSubCheck);

    std::vector<uint8_t> b_ref(16U * kShardCheck, 0U);
    auto b_r = [&](uint32_t mn, uint32_t z) -> uint8_t* {
        return b_ref.data() + (static_cast<size_t>(mn) * 256U + z) * kSubCheck;
    };
    auto a_r = [&](uint32_t mn, uint32_t z) -> const uint8_t* {
        return (mn < 10U) ? (d128[mn].data() + static_cast<size_t>(pi[z]) * kSubCheck) : nullptr;
    };
    auto scal_couple = [&](const uint8_t* ai, const uint8_t* bi, uint8_t* ao, uint8_t* bo) {
        for (size_t i = 0U; i < kSubCheck; ++i) {
            const uint8_t av = ai ? ai[i] : 0U;
            const uint8_t bv = bi ? bi[i] : 0U;
            const uint8_t u = code.gf.mul(0x02U, static_cast<uint8_t>(av ^ bv));
            ao[i] = static_cast<uint8_t>(av ^ u);
            bo[i] = static_cast<uint8_t>(bv ^ u);
        }
    };
    for (uint32_t g = 0U; g < 3U; ++g) {
        for (uint32_t z = 0U; z < 256U; ++z) {
            const uint32_t zg = code.digit(z, g);
            const uint8_t* src = a_r(g * 4U + zg, z);
            if (src) {
                std::memcpy(b_r(g * 4U + zg, z), src, kSubCheck);
            }
            for (uint32_t j = 0U; j < zg; ++j) {
                const uint32_t zp = code.set_digit(z, g, j);
                scal_couple(a_r(g * 4U + j, z), a_r(g * 4U + zg, zp), b_r(g * 4U + j, z), b_r(g * 4U + zg, zp));
            }
        }
    }
    for (uint32_t z = 0U; z < 256U; ++z) {
        for (uint32_t row = 0U; row < 4U; ++row) {
            for (uint32_t j = 0U; j < 12U; ++j) {
                code.gf.muladd_region(code.c_mat[row * 12U + j], b_r(j, z), b_r(12U + row, z), kSubCheck);
            }
        }
    }
    for (uint32_t z = 0U; z < 256U; ++z) {
        const uint32_t zp = code.digit(z, 3U);
        std::memcpy(p_scal[zp].data() + static_cast<size_t>(pi[z]) * kSubCheck, b_r(12U + zp, z), kSubCheck);
        for (uint32_t j = 0U; j < zp; ++j) {
            const uint32_t zp2 = code.set_digit(z, 3U, j);
            scal_couple(
                b_r(12U + j, z),
                b_r(12U + zp, zp2),
                p_scal[j].data() + static_cast<size_t>(pi[z]) * kSubCheck,
                p_scal[zp].data() + static_cast<size_t>(pi[zp2]) * kSubCheck);
        }
    }
    for (uint32_t j = 0U; j < 4U; ++j) {
        if (p_isal[j] != p_scal[j]) {
            std::fprintf(stderr, "[bench_adapter_clay_ref] ISA-L vs scalar 0x11D mismatch on parity %u!\n", j);
            return false;
        }
    }
    return true;
}

// Verify exact physical 4 KiB sector inflation anchors from BENCHMARK_SPEC.md section 1.1.
bool verify_spec_4k_anchors() {
    auto check_close = [](const char* label, double got, double exp, double tol) -> bool {
        if (std::fabs(got - exp) > tol) {
            std::fprintf(stderr, "[bench_adapter_clay_ref] anchor %s mismatch: got %.4f exp %.4f\n", label, got, exp);
            return false;
        }
        return true;
    };

    ClayRefCode c16(16U, 4U);
    for (auto layout : {ClayLayoutKind::LinearLsb, ClayLayoutKind::BalancedGray}) {
        const std::vector<uint32_t> pi = c16.build_layout_perm(layout);
        for (uint64_t s_tier : {262144ULL, 1048576ULL}) {
            const uint64_t sub_len = s_tier / c16.alpha;
            std::vector<TargetRepairIoSummary> targets;
            targets.reserve(c16.n);
            for (uint32_t node = 0U; node < c16.n; ++node) {
                targets.push_back(c16.plan_single_repair_io(node, layout, pi, sub_len, 4096U, 0ULL, 0ULL, 131072ULL));
            }
            const AllNodeIoAggregate agg = aggregate_all_node_io(targets, c16.k, s_tier, s_tier);
            if (layout == ClayLayoutKind::LinearLsb && s_tier == 262144ULL) {
                if (!check_close("16+4 LINEAR 256K mean", agg.all_nodes_phys_4k_mean_shards, 10.45, 0.01) ||
                    !check_close("16+4 LINEAR 256K max", agg.phys_4k_max_shards, 19.00, 0.01) ||
                    !check_close("16+4 LINEAR 256K logical", agg.all_nodes_logical_mean_shards, 4.75, 0.001)) {
                    return false;
                }
            } else if (layout == ClayLayoutKind::BalancedGray && s_tier == 262144ULL) {
                if (!check_close("16+4 BALANCED_C5 256K mean", agg.all_nodes_phys_4k_mean_shards, 16.566, 0.02)) {
                    return false;
                }
            } else if (layout == ClayLayoutKind::LinearLsb && s_tier == 1048576ULL) {
                if (!check_close("16+4 LINEAR 1M mean", agg.all_nodes_phys_4k_mean_shards, 7.60, 0.01)) {
                    return false;
                }
            } else if (layout == ClayLayoutKind::BalancedGray && s_tier == 1048576ULL) {
                if (!check_close("16+4 BALANCED_C5 1M mean", agg.all_nodes_phys_4k_mean_shards, 7.511, 0.02)) {
                    return false;
                }
            }
        }
    }

    ClayRefCode c10(10U, 4U);
    {
        const std::vector<uint32_t> pi = c10.build_layout_perm(ClayLayoutKind::BalancedGray);
        uint32_t max_runs = 0U;
        for (uint32_t node = 0U; node < c10.n; ++node) {
            const auto ts = c10.plan_single_repair_io(node, ClayLayoutKind::BalancedGray, pi, 4096ULL);
            max_runs = std::max(max_runs, ts.max_logical_runs);
        }
        if (max_runs != 19U) {
            std::fprintf(stderr, "[bench_adapter_clay_ref] 10+4 C4 max_runs got %u exp 19\n", max_runs);
            return false;
        }
    }
    {
        const std::vector<uint32_t> pi = c16.build_layout_perm(ClayLayoutKind::BalancedGray);
        uint32_t max_runs = 0U;
        for (uint32_t node = 0U; node < c16.n; ++node) {
            const auto ts = c16.plan_single_repair_io(node, ClayLayoutKind::BalancedGray, pi, 4096ULL);
            max_runs = std::max(max_runs, ts.max_logical_runs);
        }
        if (max_runs != 64U) {
            std::fprintf(stderr, "[bench_adapter_clay_ref] 16+4 C5 max_runs got %u exp 64\n", max_runs);
            return false;
        }
    }
    return true;
}

struct CliArgs {
    bool smoke = false;
    bool allow_scalar = false;
    std::string run_id = "smoke_clay";
    std::string out_axis1;
    std::string out_axis2;
    std::string out_axis5;
    int pin_cpu = -1;
};

bool parse_cli(int argc, char** argv, CliArgs& cli) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") {
            cli.smoke = true;
        } else if (a == "--allow-scalar") {
            cli.allow_scalar = true;
        } else if (a == "--run-id" && i + 1 < argc) {
            cli.run_id = argv[++i];
        } else if (a == "--out-axis1" && i + 1 < argc) {
            cli.out_axis1 = argv[++i];
        } else if (a == "--out-axis2" && i + 1 < argc) {
            cli.out_axis2 = argv[++i];
        } else if (a == "--out-axis5" && i + 1 < argc) {
            cli.out_axis5 = argv[++i];
        } else if (a == "--pin-cpu" && i + 1 < argc) {
            if (!parse_strict_int<int>(argv[++i], cli.pin_cpu) || cli.pin_cpu < 0) {
                std::fprintf(stderr, "[bench_adapter_clay_ref] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--allow-scalar] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_clay_ref] Unknown arg: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    CliArgs cli;
    if (!parse_cli(argc, argv, cli)) {
        return 2;
    }
    const std::vector<int> allowed = discover_allowed_cpus();
    const int cpu = (cli.pin_cpu >= 0) ? cli.pin_cpu : allowed[0];
    if (!pin_thread_to_cpu(cpu)) {
        std::fprintf(stderr, "[bench_adapter_clay_ref] Failed to pin thread to CPU %d\n", cpu);
        return 2;
    }

    const IsalEcEngine& isal = global_isal_engine();
    if (!isal.verify_self_test(cli.allow_scalar)) {
        std::fprintf(stderr, "[bench_adapter_clay_ref] ISA-L self-test failed!\n");
        return 2;
    }
    if (!verify_frozen_10_4_delta_golden()) {
        return 2;
    }
    if (!verify_spec_4k_anchors()) {
        return 2;
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w2.open(cli.out_axis2, axis2_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_clay_ref] Failed to open output CSVs\n");
        return 2;
    }

    struct GeomCase {
        const char* name;
        uint32_t k;
        uint32_t r;
        uint64_t s_req;
    };
    const std::vector<GeomCase> cases = cli.smoke
        ? std::vector<GeomCase>{
              {"6+3", 6U, 3U, 65536ULL},
              {"10+4", 10U, 4U, 262144ULL},
              {"16+4", 16U, 4U, 262144ULL}
          }
        : std::vector<GeomCase>{
              {"6+3", 6U, 3U, 262144ULL},
              {"10+4", 10U, 4U, 262144ULL},
              {"12+4", 12U, 4U, 262144ULL},
              {"16+4", 16U, 4U, 1048576ULL}
          };

    uint64_t obs1 = 0ULL;
    uint64_t obs2 = 0ULL;
    uint64_t obs5 = 0ULL;
    uint32_t verified_repairs = 0U;
    uint32_t verified_multi_decodes = 0U;

    for (const auto& gc : cases) {
        ClayRefCode code(gc.k, gc.r);
        const uint64_t s_eff = align_shard_up(gc.s_req, static_cast<uint64_t>(code.alpha) * 64ULL);
        const size_t sub_len = static_cast<size_t>(s_eff / code.alpha);
        code.preallocate_scratch(sub_len);

        const std::vector<ClayLayoutKind> layouts = (gc.r == 4U)
            ? std::vector<ClayLayoutKind>{ClayLayoutKind::CephMsb, ClayLayoutKind::LinearLsb,
                                          ClayLayoutKind::BalancedGray, ClayLayoutKind::FullDecodeControl}
            : std::vector<ClayLayoutKind>{ClayLayoutKind::CephMsb, ClayLayoutKind::LinearLsb};

        for (ClayLayoutKind layout : layouts) {
            const std::vector<uint32_t> pi = code.build_layout_perm(layout);

            std::vector<AlignedBuffer> shards(code.n);
            for (uint32_t i = 0U; i < code.n; ++i) {
                if (!shards[i].allocate(static_cast<size_t>(s_eff), 64U)) {
                    return 2;
                }
                if (i < code.k) {
                    fill_deterministic_payload(
                        shards[i].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                        (static_cast<uint64_t>(gc.k) << 16U) ^ i);
                } else {
                    shards[i].poison(0xCC);
                }
            }

            std::vector<const uint8_t*> d_ptrs(code.k);
            std::vector<uint8_t*> p_ptrs(code.r);
            for (uint32_t i = 0U; i < code.k; ++i) {
                d_ptrs[i] = shards[i].data();
            }
            for (uint32_t j = 0U; j < code.r; ++j) {
                p_ptrs[j] = shards[code.k + j].data();
            }

            const size_t enc_reps = cli.smoke ? 1U : 5U;
            if (!cli.smoke) {
                code.encode(d_ptrs, p_ptrs, pi, sub_len);
            }
            std::vector<uint64_t> enc_samples;
            enc_samples.reserve(enc_reps);
            for (size_t rep = 0U; rep < enc_reps; ++rep) {
                const uint64_t enc_t0 = steady_now_ns();
                code.encode(d_ptrs, p_ptrs, pi, sub_len);
                enc_samples.push_back(steady_now_ns() - enc_t0);
            }
            std::sort(enc_samples.begin(), enc_samples.end());
            const uint64_t enc_ns = enc_samples[enc_samples.size() / 2U];

            if (w5.is_open()) {
                const std::string kat_hex = sha256_hex_prefix_16(shards[code.k].data(), static_cast<size_t>(s_eff));
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = canonical_cell_id(gc.name, gc.s_req);
                ck.observation_id = "ax5_clay_" + std::to_string(++obs5);
                ck.axis = 5U;
                ck.geometry = gc.name;
                ck.k = code.k;
                ck.n = code.n;
                ck.r_total = code.r;
                ck.r_global = code.r;
                ck.s_requested_bytes = gc.s_req;
                ck.s_effective_bytes = s_eff;
                ck.s_allocated_bytes = s_eff;
                ck.codec_id = (layout == ClayLayoutKind::CephMsb || layout == ClayLayoutKind::FullDecodeControl)
                                  ? "ceph_clay"
                                  : "clay_ref";
                ck.adapter_variant = layout_name(layout);
                ck.profile_id = "100";
                ck.layout_id = layout_name(layout);
                ck.field_id = "GF256_0x11D";
                ck.field_bits = 8U;
                ck.alpha = code.alpha;
                ck.isa_requested = "AUTO";
                ck.isa_actual = isal.schema_isa_actual();
                ck.threads = 1U;
                ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                ck.failure_mask = "0";
                ck.failure_class = "encode";
                ck.evidence_kind = "MEASURED";
                ck.model_id = "in_tree_isal_pft_t2_cauchy_model";
                char tail[256];
                std::snprintf(
                    tail, sizeof(tail),
                    ",encode,warm_plan,1,%llu,0,%llu,0,0,0,0,%llu,,,,,,%s",
                    static_cast<unsigned long long>(static_cast<uint64_t>(code.n) * s_eff),
                    static_cast<unsigned long long>(enc_ns),
                    static_cast<unsigned long long>(static_cast<uint64_t>(code.n) * s_eff),
                    kat_hex.c_str());
                w5.write_line(format_common_key(ck) + tail);
            }

            std::vector<TargetRepairIoSummary> targets;
            targets.reserve(code.n);
            AlignedBuffer recovered;
            if (!recovered.allocate(static_cast<size_t>(s_eff), 64U)) {
                return 2;
            }

            for (uint32_t target = 0U; target < code.n; ++target) {
                const TargetRepairIoSummary io = code.plan_single_repair_io(
                    target, layout, pi, static_cast<uint64_t>(sub_len), 4096U, 0ULL, 0ULL, 131072ULL);
                targets.push_back(io);

                const bool run_verify = (!cli.smoke) || (code.alpha <= 256U) || ((target % code.r) == 0U);
                uint64_t exec_ns = 0ULL;
                if (run_verify) {
                    const size_t rep_cnt = (!cli.smoke && target == 0U) ? 5U : 1U;
                    recovered.poison(0xEE);
                    if (layout == ClayLayoutKind::FullDecodeControl) {
                        std::vector<const uint8_t*> in_s(code.n, nullptr);
                        for (uint32_t i = 0U; i < code.n; ++i) {
                            if (i != target) {
                                in_s[i] = shards[i].data();
                            }
                        }
                        std::vector<uint32_t> erased = {target};
                        std::vector<uint8_t*> outs = {recovered.data()};
                        if (!cli.smoke && target == 0U) {
                            if (!code.decode_erasures(in_s, erased, outs, pi, sub_len)) {
                                return 2;
                            }
                        }
                        std::vector<uint64_t> samples;
                        samples.reserve(rep_cnt);
                        for (size_t rep = 0U; rep < rep_cnt; ++rep) {
                            const uint64_t r0 = steady_now_ns();
                            const bool ok = code.decode_erasures(in_s, erased, outs, pi, sub_len);
                            samples.push_back(steady_now_ns() - r0);
                            if (!ok) {
                                std::fprintf(stderr, "[bench_adapter_clay_ref] full decode FAILED geom=%s target=%u\n",
                                             gc.name, target);
                                return 2;
                            }
                        }
                        std::sort(samples.begin(), samples.end());
                        exec_ns = samples[samples.size() / 2U];
                        if (std::memcmp(recovered.data(), shards[target].data(), static_cast<size_t>(s_eff)) != 0) {
                            std::fprintf(stderr, "[bench_adapter_clay_ref] full decode mismatch geom=%s target=%u\n",
                                         gc.name, target);
                            return 2;
                        }
                    } else {
                        const uint32_t m_t = code.ext_to_mother(target);
                        const uint32_t g_star = m_t / code.r;
                        const uint32_t u_star = m_t % code.r;
                        std::vector<std::vector<const uint8_t*>> slices(
                            code.n, std::vector<const uint8_t*>(code.alpha, nullptr));
                        for (uint32_t h = 0U; h < code.n; ++h) {
                            if (h == target) {
                                continue;
                            }
                            for (uint32_t z = 0U; z < code.alpha; ++z) {
                                if (code.digit(z, g_star) == u_star) {
                                    slices[h][z] = shards[h].data() + static_cast<size_t>(pi[z]) * sub_len;
                                }
                            }
                        }
                        if (!code.validate_helper_slices(target, slices)) {
                            return 2;
                        }
                        if (!cli.smoke && target == 0U) {
                            if (!code.repair_single_from_slices(target, slices, recovered.data(), pi, sub_len)) {
                                return 2;
                            }
                        }
                        std::vector<uint64_t> samples;
                        samples.reserve(rep_cnt);
                        for (size_t rep = 0U; rep < rep_cnt; ++rep) {
                            const uint64_t r0 = steady_now_ns();
                            const bool ok = code.repair_single_from_slices(target, slices, recovered.data(), pi, sub_len);
                            samples.push_back(steady_now_ns() - r0);
                            if (!ok) {
                                std::fprintf(stderr, "[bench_adapter_clay_ref] partial repair FAILED geom=%s layout=%s target=%u\n",
                                             gc.name, layout_name(layout), target);
                                return 2;
                            }
                        }
                        std::sort(samples.begin(), samples.end());
                        exec_ns = samples[samples.size() / 2U];
                        if (std::memcmp(recovered.data(), shards[target].data(), static_cast<size_t>(s_eff)) != 0) {
                            std::fprintf(stderr, "[bench_adapter_clay_ref] partial repair mismatch geom=%s layout=%s target=%u\n",
                                         gc.name, layout_name(layout), target);
                            return 2;
                        }
                    }
                    ++verified_repairs;
                }

                if (w1.is_open()) {
                    const uint32_t m_t = code.ext_to_mother(target);
                    const int32_t g_star = static_cast<int32_t>(m_t / code.r);
                    const std::string fmask = single_node_failure_mask(target);
                    for (const auto& hst : io.helpers) {
                        CommonKey ck;
                        ck.run_id = cli.run_id;
                        ck.cell_id = canonical_cell_id(gc.name, gc.s_req);
                        ck.observation_id = "ax1_clay_" + std::to_string(++obs1);
                        ck.axis = 1U;
                        ck.geometry = gc.name;
                        ck.k = code.k;
                        ck.n = code.n;
                        ck.r_total = code.r;
                        ck.r_global = code.r;
                        ck.s_requested_bytes = gc.s_req;
                        ck.s_effective_bytes = s_eff;
                        ck.s_allocated_bytes = s_eff;
                        ck.codec_id = (layout == ClayLayoutKind::CephMsb || layout == ClayLayoutKind::FullDecodeControl)
                                          ? "ceph_clay"
                                          : "clay_ref";
                        ck.adapter_variant = layout_name(layout);
                        ck.profile_id = "100";
                        ck.layout_id = layout_name(layout);
                        ck.field_id = "GF256_0x11D";
                        ck.field_bits = 8U;
                        ck.alpha = code.alpha;
                        ck.isa_actual = isal.schema_isa_actual();
                        ck.cache_regime = "io_geometry";
                        ck.failure_mask = fmask;
                        ck.failure_class = "single";
                        ck.target_node = static_cast<int32_t>(target);
                        ck.target_group = g_star;
                        ck.evidence_kind = "MEASURED";
                ck.model_id = "in_tree_isal_pft_t2_cauchy_model";
                        char tail[256];
                        std::snprintf(
                            tail, sizeof(tail),
                            ",%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u,%u,%u",
                            hst.helper_node, hst.sector_bytes,
                            static_cast<unsigned long long>(hst.base_offset_bytes),
                            static_cast<unsigned long long>(hst.max_gap_bytes),
                            static_cast<unsigned long long>(hst.max_transfer_bytes),
                            static_cast<unsigned long long>(hst.logical_bytes),
                            static_cast<unsigned long long>(hst.sector_4k_bytes),
                            static_cast<unsigned long long>(hst.coalesced_bytes),
                            static_cast<unsigned long long>(hst.overread_bytes),
                            static_cast<unsigned long long>(hst.net_trimmed_bytes),
                            static_cast<unsigned long long>(hst.net_raw_bytes),
                            hst.logical_runs, hst.extents_exact, hst.extents_coalesced, hst.nvme_split_cmds);
                        w1.write_line(format_common_key(ck) + tail);
                    }
                }

                if (w2.is_open() && target == 0U && run_verify) {
                    const std::string meas_obs_id = "ax2_clay_" + std::to_string(++obs2);
                    CommonKey ck;
                    ck.run_id = cli.run_id;
                    ck.cell_id = canonical_cell_id(gc.name, gc.s_req);
                    ck.observation_id = meas_obs_id;
                    ck.axis = 2U;
                    ck.geometry = gc.name;
                    ck.k = code.k;
                    ck.n = code.n;
                    ck.r_total = code.r;
                    ck.r_global = code.r;
                    ck.s_requested_bytes = gc.s_req;
                    ck.s_effective_bytes = s_eff;
                    ck.s_allocated_bytes = s_eff;
                    ck.codec_id = (layout == ClayLayoutKind::CephMsb || layout == ClayLayoutKind::FullDecodeControl)
                                      ? "ceph_clay"
                                      : "clay_ref";
                    ck.adapter_variant = layout_name(layout);
                    ck.profile_id = "100";
                    ck.layout_id = layout_name(layout);
                    ck.field_id = "GF256_0x11D";
                    ck.field_bits = 8U;
                    ck.alpha = code.alpha;
                    ck.isa_actual = isal.schema_isa_actual();
                    ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                    ck.failure_mask = "0x1";
                    ck.failure_class = "single";
                    ck.target_node = 0;
                    ck.target_group = 0;
                    ck.evidence_kind = "MEASURED";
                ck.model_id = "in_tree_isal_pft_t2_cauchy_model";
                    const uint64_t dist_b = io.logical_bytes + s_eff;
                    char tail[256];
                    std::snprintf(
                        tail, sizeof(tail),
                        ",repair_single,warm_plan,1,%llu,0,0,0,%llu,0,%llu,%llu,1,4096,8,131072,,,,,,,",
                        static_cast<unsigned long long>(dist_b),
                        static_cast<unsigned long long>(exec_ns),
                        static_cast<unsigned long long>(exec_ns),
                        static_cast<unsigned long long>(s_eff));
                    w2.write_line(format_common_key(ck) + tail);

                    DeviceNetModelParams mp{};
                    mp.model_id = "nvme_gen4_25g_star";
                    const ModeledWalltimeUs mw = evaluate_rebuild_model(
                        io, mp, s_eff, 1U, 0.0, static_cast<double>(exec_ns) * 1e-3, 0.0, 8U);
                    CommonKey ck_d = ck;
                    ck_d.observation_id = "ax2_clay_" + std::to_string(++obs2);
                    ck_d.evidence_kind = "DERIVED";
                    ck_d.cpu_obs_table = "axis2_rebuild_walltime_obs.csv";
                    ck_d.cpu_obs_id = meas_obs_id;
                    ck_d.model_id = mp.model_id;
                    char tail_d[320];
                    std::snprintf(
                        tail_d, sizeof(tail_d),
                        ",repair_single,warm_plan,1,%llu,0,0,0,%llu,0,%llu,%llu,1,4096,8,131072,%.3f,%.3f,%.3f,%.3f,%llu,%.3f,",
                        static_cast<unsigned long long>(dist_b),
                        static_cast<unsigned long long>(exec_ns),
                        static_cast<unsigned long long>(exec_ns),
                        static_cast<unsigned long long>(s_eff),
                        mw.disk_us, mw.net_star_us, mw.wall_serial_us, mw.wall_pipe_us,
                        static_cast<unsigned long long>(mw.ppr_state_bytes), mw.wall_ppr_us);
                    w2.write_line(format_common_key(ck_d) + tail_d);
                }
            }

            if (layout == ClayLayoutKind::LinearLsb) {
                std::vector<uint32_t> erased;
                erased.push_back(0U);
                erased.push_back(code.k - 1U);
                erased.push_back(code.k);
                if (code.r >= 4U) {
                    erased.push_back(code.n - 1U);
                }
                std::vector<const uint8_t*> in_s(code.n, nullptr);
                for (uint32_t i = 0U; i < code.n; ++i) {
                    in_s[i] = shards[i].data();
                }
                std::vector<AlignedBuffer> rec_bufs(erased.size());
                std::vector<uint8_t*> out_ptrs(erased.size());
                for (size_t idx = 0U; idx < erased.size(); ++idx) {
                    in_s[erased[idx]] = nullptr;
                    if (!rec_bufs[idx].allocate(static_cast<size_t>(s_eff), 64U)) {
                        return 2;
                    }
                    rec_bufs[idx].poison(0x77);
                    out_ptrs[idx] = rec_bufs[idx].data();
                }
                if (!code.decode_erasures(in_s, erased, out_ptrs, pi, sub_len)) {
                    std::fprintf(stderr, "[bench_adapter_clay_ref] full-R decode failed geom=%s\n", gc.name);
                    return 2;
                }
                for (size_t idx = 0U; idx < erased.size(); ++idx) {
                    if (std::memcmp(rec_bufs[idx].data(), shards[erased[idx]].data(), static_cast<size_t>(s_eff)) != 0) {
                        std::fprintf(stderr, "[bench_adapter_clay_ref] full-R decode byte mismatch geom=%s idx=%zu\n",
                                     gc.name, idx);
                        return 2;
                    }
                }
                ++verified_multi_decodes;
            }

            const AllNodeIoAggregate agg = aggregate_all_node_io(targets, code.k, gc.s_req, s_eff);
            std::printf(
                "[bench_adapter_clay_ref] geom=%-5s S=%7llu layout=%-23s isa=%-16s log_mean=%.3fS phys4k_mean=%.3fS "
                "(worst=%.3fS cut_req=%.3fx cut_eff=%.3fx max_ext=%u)\n",
                gc.name,
                static_cast<unsigned long long>(gc.s_req),
                layout_name(layout),
                isal.active_tier_label(),
                agg.all_nodes_logical_mean_shards,
                agg.all_nodes_phys_4k_mean_shards,
                agg.phys_4k_max_shards,
                agg.phys_4k_cut_req_ratio_of_means,
                agg.phys_4k_cut_eff_ratio_of_means,
                agg.max_helper_extents_max);
        }
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_clay_ref] Failed to flush/close CSV outputs\n");
        return 2;
    }
    std::printf("[bench_adapter_clay_ref] PASS isa=%s (%s) golden_10_4_delta=1 spec_4k_anchors=1 repairs=%u multi_decodes=%u\n",
                isal.active_tier_label(), isal.linkage_mode(), verified_repairs, verified_multi_decodes);
    return 0;
}
