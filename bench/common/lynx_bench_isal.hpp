#ifndef LYNX_BENCH_ISAL_HPP
#define LYNX_BENCH_ISAL_HPP

#include "lynx_bench_gf256.hpp"

#ifndef LYNX_BENCH_HAS_ISAL
#define LYNX_BENCH_HAS_ISAL 0
#endif

#if LYNX_BENCH_HAS_ISAL
#if defined(LYNX_ISAL_HEADER_SUBDIR) && LYNX_ISAL_HEADER_SUBDIR
#include <isa-l/erasure_code.h>
#include <isa-l/raid.h>
#else
#include <erasure_code.h>
#include <raid.h>
#endif
#elif defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace lynx_bench {

// ============================================================================
// Canonical (1 of 8) F_2-linear field isomorphism phi: GF(2^8)(0x11B) -> GF(2^8)(0x11D)
// mapping generator alpha (root of X^8 + X^4 + X^3 + X + 1 = 0) to canonical
// smallest root r0 = 0x03 in GF(2^8)(0x11D). Preserves addition (XOR),
// multiplication, multiplicative inverses, and all matrix determinants/ranks.
// ============================================================================
struct Gf256Isomorphism11BTo11D {
    Gf256Field gf11b;
    Gf256Field gf11d;
    uint8_t root_in_11d = 0U;
    std::array<uint8_t, 256U> to_11d{};
    std::array<uint8_t, 256U> to_11b{};

    Gf256Isomorphism11BTo11D() : gf11b(0x11BU), gf11d(0x11DU) {
        for (uint32_t cand = 2U; cand < 256U; ++cand) {
            const uint8_t r = static_cast<uint8_t>(cand);
            const uint8_t r2 = gf11d.mul(r, r);
            const uint8_t r3 = gf11d.mul(r2, r);
            const uint8_t r4 = gf11d.mul(r2, r2);
            const uint8_t r8 = gf11d.mul(r4, r4);
            if ((r8 ^ r4 ^ r3 ^ r ^ 1U) == 0U) {
                root_in_11d = r;
                break;
            }
        }
        std::array<uint8_t, 8U> r_pow{};
        uint8_t cur = 1U;
        for (size_t b = 0U; b < 8U; ++b) {
            r_pow[b] = cur;
            cur = gf11d.mul(cur, root_in_11d);
        }
        for (uint32_t x = 0U; x < 256U; ++x) {
            uint8_t y = 0U;
            for (size_t b = 0U; b < 8U; ++b) {
                if (((x >> b) & 1U) != 0U) {
                    y = static_cast<uint8_t>(y ^ r_pow[b]);
                }
            }
            to_11d[x] = y;
            to_11b[y] = static_cast<uint8_t>(x);
        }
    }

    bool verify_homomorphism() const noexcept {
        if (root_in_11d != 0x03U || to_11d[0U] != 0U || to_11d[1U] != 1U) {
            return false;
        }
        for (uint32_t a = 0U; a < 256U; ++a) {
            const uint8_t a8 = static_cast<uint8_t>(a);
            if (to_11b[to_11d[a8]] != a8) {
                return false;
            }
            for (uint32_t b = 0U; b < 256U; ++b) {
                const uint8_t b8 = static_cast<uint8_t>(b);
                if (to_11d[static_cast<uint8_t>(a8 ^ b8)] != static_cast<uint8_t>(to_11d[a8] ^ to_11d[b8])) {
                    return false;
                }
                const uint8_t prod_11b = gf11b.mul(a8, b8);
                const uint8_t prod_11d = gf11d.mul(to_11d[a8], to_11d[b8]);
                if (to_11d[prod_11b] != prod_11d) {
                    return false;
                }
            }
        }
        return true;
    }
};

// ============================================================================
// Zero-allocation 512-bit Intel ISA-L Erasure Coding & RAID-XOR Bridge
// Supports both compile-time libisal.a linkage (LYNX_BENCH_HAS_ISAL=1) and
// automatic runtime dlopen discovery when built via root CMakeLists.txt.
// ============================================================================
class IsalEcEngine {
public:
    using EcInitTablesFn = void (*)(int, int, unsigned char*, unsigned char*);
    using EcEncodeDataFn = void (*)(int, int, int, unsigned char*, unsigned char**, unsigned char**);
    using XorGenFn = int (*)(int, int, void**);

    static constexpr uint32_t kMaxStackInputs = 128U;
    static constexpr uint32_t kMaxStackOutputs = 64U;

    IsalEcEngine() : gf11d_(0x11DU) {
#if LYNX_BENCH_HAS_ISAL
        init_tables_fn_ = &::ec_init_tables;
        encode_data_fn_ = &::ec_encode_data;
        xor_gen_fn_ = &::xor_gen;
        available_ = true;
        sym_has_avx512_gfni_ = true;
        linkage_mode_ = "static_isal";
#elif defined(__linux__) || defined(__APPLE__)
        const char* env_so = std::getenv("LYNX_ISAL_SO");
        const char* env_root = std::getenv("LYNX_ISAL_ROOT");
        const bool explicit_so = (env_so != nullptr && env_so[0] != '\0');
        const bool explicit_root = (env_root != nullptr && env_root[0] != '\0');
        std::vector<std::string> candidates;
        if (explicit_so) {
            candidates.emplace_back(env_so);
        } else if (explicit_root) {
            candidates.push_back(std::string(env_root) + "/lib/libisal.so");
            candidates.push_back(std::string(env_root) + "/lib64/libisal.so");
            candidates.push_back(std::string(env_root) + "/lib/libisal.so.2");
            candidates.push_back(std::string(env_root) + "/lib64/libisal.so.2");
        } else {
            candidates.emplace_back("libisal.so.2");
            candidates.emplace_back("libisal.so");
        }

        for (const std::string& path : candidates) {
            void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (h == nullptr) {
                continue;
            }
            void* s_init = ::dlsym(h, "ec_init_tables");
            void* s_enc = ::dlsym(h, "ec_encode_data");
            void* s_xor = ::dlsym(h, "xor_gen");
            if (s_init != nullptr && s_enc != nullptr && s_xor != nullptr) {
                std::memcpy(&init_tables_fn_, &s_init, sizeof(init_tables_fn_));
                std::memcpy(&encode_data_fn_, &s_enc, sizeof(encode_data_fn_));
                std::memcpy(&xor_gen_fn_, &s_xor, sizeof(xor_gen_fn_));
                dl_handle_ = h;
                available_ = true;
                sym_has_avx512_gfni_ = (::dlsym(h, "ec_encode_data_avx512_gfni") != nullptr);
                linkage_mode_ = "dlopen_isal";
                break;
            }
            ::dlclose(h);
        }
        if ((explicit_so || explicit_root) && !available_) {
            explicit_override_failed_ = true;
        }
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (available_ && sym_has_avx512_gfni_) {
            __builtin_cpu_init();
            if (__builtin_cpu_supports("gfni") &&
                __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl")) {
                has_avx512_gfni_ = true;
            }
        }
#endif
        // Precompute 1-row all-ones gftbls up to kMaxStackInputs for unaligned XOR fallback.
        ones_row_.assign(kMaxStackInputs, 1U);
        ones_gftbls_.assign(static_cast<size_t>(32U) * kMaxStackInputs, 0U);
        if (available_) {
            init_tables_fn_(static_cast<int>(kMaxStackInputs), 1, ones_row_.data(), ones_gftbls_.data());
        }
    }

    ~IsalEcEngine() {
#if !LYNX_BENCH_HAS_ISAL && (defined(__linux__) || defined(__APPLE__))
        if (dl_handle_ != nullptr) {
            ::dlclose(dl_handle_);
            dl_handle_ = nullptr;
        }
#endif
    }

    IsalEcEngine(const IsalEcEngine&) = delete;
    IsalEcEngine& operator=(const IsalEcEngine&) = delete;

    bool available() const noexcept { return available_; }
    bool allow_scalar() const noexcept { return allow_scalar_; }
    void set_allow_scalar(bool allow) const noexcept { allow_scalar_ = allow; }
    bool has_avx512_gfni() const noexcept { return has_avx512_gfni_; }
    const char* linkage_mode() const noexcept { return linkage_mode_; }
    const Gf256Field& gf11d() const noexcept { return gf11d_; }

    const char* schema_isa_actual() const noexcept {
        return available_ ? "ISAL_AUTO" : "SCALAR_REF";
    }

    const char* active_tier_label() const noexcept {
        if (!available_) {
            return "SCALAR_REF";
        }
        return has_avx512_gfni_ ? "ISAL_AVX512_GFNI" : "ISAL_SIMD";
    }

    void init_tables(uint32_t k_in, uint32_t rows_out, const uint8_t* mat, std::vector<uint8_t>& gftbls_out) const {
        if (k_in > kMaxStackInputs || rows_out > kMaxStackOutputs ||
            (k_in > 0U && rows_out > 0U && mat == nullptr)) {
            std::fprintf(
                stderr,
                "FATAL [lynx_bench_isal]: invalid init_tables(k_in=%u, rows_out=%u, mat=%p)\n",
                k_in, rows_out, static_cast<const void*>(mat));
            std::abort();
        }
        const uint64_t tbl_bytes = static_cast<uint64_t>(32U) * static_cast<uint64_t>(k_in) * static_cast<uint64_t>(rows_out);
        gftbls_out.assign(static_cast<size_t>(tbl_bytes), 0U);
        if (available_ && k_in > 0U && rows_out > 0U) {
            init_tables_fn_(
                static_cast<int>(k_in),
                static_cast<int>(rows_out),
                const_cast<unsigned char*>(mat),
                gftbls_out.data());
        }
    }

    inline void encode_matrix(
        size_t len,
        uint32_t k_in,
        uint32_t rows_out,
        const uint8_t* mat,
        const uint8_t* gftbls,
        const uint8_t* const* srcs,
        uint8_t* const* dsts) const noexcept {
        if (len == 0U || rows_out == 0U) {
            return;
        }
        if (k_in == 0U) {
            for (uint32_t r = 0U; r < rows_out; ++r) {
                std::memset(dsts[r], 0, len);
            }
            return;
        }
        if (available_ && gftbls != nullptr && len <= 0x7FFFFFFFU &&
            k_in <= kMaxStackInputs && rows_out <= kMaxStackOutputs &&
            (len >= 32U || has_avx512_gfni_)) {
            unsigned char* s_arr[kMaxStackInputs];
            unsigned char* d_arr[kMaxStackOutputs];
            for (uint32_t i = 0U; i < k_in; ++i) {
                s_arr[i] = const_cast<unsigned char*>(srcs[i]);
            }
            for (uint32_t r = 0U; r < rows_out; ++r) {
                d_arr[r] = dsts[r];
            }
            encode_data_fn_(
                static_cast<int>(len),
                static_cast<int>(k_in),
                static_cast<int>(rows_out),
                const_cast<unsigned char*>(gftbls),
                s_arr,
                d_arr);
            return;
        }

        if (explicit_override_failed_ || !allow_scalar_ || mat == nullptr) {
            std::fprintf(
                stderr,
                "[IsalEcEngine] FATAL: refusing non-ISA-L encode_matrix fallback "
                "(available=%d, explicit_override_failed=%d, allow_scalar=%d, gftbls=%p, len=%zu, k=%u, rows=%u).\n",
                available_ ? 1 : 0,
                explicit_override_failed_ ? 1 : 0,
                allow_scalar_ ? 1 : 0,
                static_cast<const void*>(gftbls),
                len,
                k_in,
                rows_out);
            std::abort();
        }
        // Scalar 0x11D fallback (strictly reachable ONLY with explicit --allow-scalar).
        for (uint32_t r = 0U; r < rows_out; ++r) {
            std::memset(dsts[r], 0, len);
            for (uint32_t c = 0U; c < k_in; ++c) {
                const uint8_t coeff = mat[static_cast<size_t>(r) * k_in + c];
                if (coeff != 0U) {
                    gf11d_.muladd_region(coeff, srcs[c], dsts[r], len);
                }
            }
        }
    }

    inline void xor_regions(
        size_t len,
        uint32_t num_srcs,
        const uint8_t* const* srcs,
        uint8_t* dst) const noexcept {
        if (len == 0U) {
            return;
        }
        if (num_srcs == 0U) {
            std::memset(dst, 0, len);
            return;
        }
        if (num_srcs == 1U) {
            std::memcpy(dst, srcs[0], len);
            return;
        }
        if (available_ && !explicit_override_failed_ && num_srcs <= kMaxStackInputs && len <= 0x7FFFFFFFU) {
            bool aligned32 = ((reinterpret_cast<uintptr_t>(dst) & 31U) == 0U);
            for (uint32_t i = 0U; i < num_srcs && aligned32; ++i) {
                aligned32 = ((reinterpret_cast<uintptr_t>(srcs[i]) & 31U) == 0U);
            }
            if (aligned32 && len >= 64U) {
                if (xor_gen_fn_ == nullptr) {
                    std::fprintf(stderr, "[IsalEcEngine] FATAL: ISA-L xor_gen symbol missing.\n");
                    std::abort();
                }
                void* ptrs[kMaxStackInputs + 1U];
                for (uint32_t i = 0U; i < num_srcs; ++i) {
                    ptrs[i] = const_cast<uint8_t*>(srcs[i]);
                }
                ptrs[num_srcs] = dst;
                const int xrc = xor_gen_fn_(static_cast<int>(num_srcs + 1U), static_cast<int>(len), ptrs);
                if (xrc != 0) {
                    std::fprintf(
                        stderr,
                        "[IsalEcEngine] FATAL: ISA-L xor_gen failed (rc=%d, vects=%u, len=%zu).\n",
                        xrc,
                        num_srcs + 1U,
                        len);
                    std::abort();
                }
                return;
            }
            if (len >= 32U || has_avx512_gfni_) {
                uint8_t* d_one[1] = {dst};
                encode_matrix(len, num_srcs, 1U, ones_row_.data(), ones_gftbls_.data(), srcs, d_one);
                return;
            }
        }
        if (explicit_override_failed_ || !allow_scalar_) {
            std::fprintf(
                stderr,
                "[IsalEcEngine] FATAL: refusing non-ISA-L xor_regions scalar fallback "
                "(available=%d, explicit_override_failed=%d, allow_scalar=%d, len=%zu, num_srcs=%u).\n",
                available_ ? 1 : 0,
                explicit_override_failed_ ? 1 : 0,
                allow_scalar_ ? 1 : 0,
                len,
                num_srcs);
            std::abort();
        }
        std::memcpy(dst, srcs[0], len);
        for (uint32_t i = 1U; i < num_srcs; ++i) {
            gf11d_.muladd_region(1U, srcs[i], dst, len);
        }
    }

    bool verify_self_test(bool allow_scalar = false) const {
        allow_scalar_ = allow_scalar;
        if (explicit_override_failed_) {
            std::fprintf(
                stderr,
                "[IsalEcEngine] FATAL: explicit LYNX_ISAL_SO / LYNX_ISAL_ROOT failed to load valid ISA-L "
                "(ec_init_tables + ec_encode_data + xor_gen required).\n");
            return false;
        }
        if (!available_ && !allow_scalar) {
            std::fprintf(
                stderr,
                "[IsalEcEngine] FATAL: Intel ISA-L library not found! Refusing silent SCALAR_REF fallback "
                "(configure -DLYNX_ISAL_ROOT=<prefix>, set LYNX_ISAL_ROOT / LYNX_ISAL_SO, or pass --allow-scalar).\n");
            return false;
        }
        constexpr uint32_t kIn = 10U;
        constexpr uint32_t rOut = 4U;
        std::vector<uint8_t> mat(static_cast<size_t>(kIn) * rOut, 0U);
        for (uint32_t r = 0U; r < rOut; ++r) {
            for (uint32_t c = 0U; c < kIn; ++c) {
                mat[static_cast<size_t>(r) * kIn + c] = gf11d_.inv(static_cast<uint8_t>((kIn + r) ^ c));
            }
        }
        std::vector<uint8_t> tbls;
        init_tables(kIn, rOut, mat.data(), tbls);

        const std::vector<size_t> test_lens = (allow_scalar || has_avx512_gfni_)
            ? std::vector<size_t>{size_t{1U}, size_t{31U}, size_t{32U}, size_t{64U}, size_t{256U}, size_t{4096U}}
            : std::vector<size_t>{size_t{32U}, size_t{64U}, size_t{256U}, size_t{4096U}};
        auto align64_ptr = [](std::vector<uint8_t>& buf) noexcept -> uint8_t* {
            const uintptr_t p = (reinterpret_cast<uintptr_t>(buf.data()) + 63U) & ~uintptr_t{63U};
            return reinterpret_cast<uint8_t*>(p);
        };
        for (size_t len : test_lens) {
            std::vector<std::vector<uint8_t>> src_raw(kIn, std::vector<uint8_t>(len + 64U, 0U));
            std::vector<std::vector<uint8_t>> got_raw(rOut, std::vector<uint8_t>(len + 64U, 0xAAU));
            std::vector<std::vector<uint8_t>> exp(rOut, std::vector<uint8_t>(len, 0U));
            std::vector<const uint8_t*> s_ptrs(kIn);
            std::vector<uint8_t*> g_ptrs(rOut);
            for (uint32_t c = 0U; c < kIn; ++c) {
                uint8_t* sp = align64_ptr(src_raw[c]);
                for (size_t i = 0U; i < len; ++i) {
                    sp[i] = static_cast<uint8_t>((c * 37U + i * 13U + 0x5AU) & 0xFFU);
                }
                s_ptrs[c] = sp;
            }
            for (uint32_t r = 0U; r < rOut; ++r) {
                g_ptrs[r] = align64_ptr(got_raw[r]);
                for (uint32_t c = 0U; c < kIn; ++c) {
                    gf11d_.muladd_region(mat[static_cast<size_t>(r) * kIn + c], s_ptrs[c], exp[r].data(), len);
                }
            }
            encode_matrix(len, kIn, rOut, mat.data(), tbls.data(), s_ptrs.data(), g_ptrs.data());
            for (uint32_t r = 0U; r < rOut; ++r) {
                if (std::memcmp(g_ptrs[r], exp[r].data(), len) != 0) {
                    return false;
                }
            }
            // Also verify 64 B-aligned xor_regions / xor_gen path directly
            if (len >= 64U || allow_scalar || has_avx512_gfni_) {
                std::vector<uint8_t> xgot_raw(len + 64U, 0x55U);
                uint8_t* xgot = align64_ptr(xgot_raw);
                std::vector<uint8_t> xexp(len, 0U);
                for (uint32_t c = 0U; c < kIn; ++c) {
                    for (size_t i = 0U; i < len; ++i) {
                        xexp[i] ^= s_ptrs[c][i];
                    }
                }
                xor_regions(len, kIn, s_ptrs.data(), xgot);
                if (std::memcmp(xgot, xexp.data(), len) != 0) {
                    return false;
                }
            }
        }
        return true;
    }

private:
    Gf256Field gf11d_;
    EcInitTablesFn init_tables_fn_ = nullptr;
    EcEncodeDataFn encode_data_fn_ = nullptr;
    XorGenFn xor_gen_fn_ = nullptr;
#if !LYNX_BENCH_HAS_ISAL && (defined(__linux__) || defined(__APPLE__))
    void* dl_handle_ = nullptr;
#endif
    bool available_ = false;
    bool explicit_override_failed_ = false;
    mutable bool allow_scalar_ = false;
    bool sym_has_avx512_gfni_ = false;
    bool has_avx512_gfni_ = false;
    const char* linkage_mode_ = "scalar_fallback";
    std::vector<uint8_t> ones_row_;
    std::vector<uint8_t> ones_gftbls_;
};

inline const IsalEcEngine& global_isal_engine() {
    static const IsalEcEngine eng;
    return eng;
}

} // namespace lynx_bench

#endif // LYNX_BENCH_ISAL_HPP
