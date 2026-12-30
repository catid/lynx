#ifndef LYNX_BENCH_GF256_HPP
#define LYNX_BENCH_GF256_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lynx_bench {

// Self-contained GF(2^8) table supporting both AES (0x11B) and Ceph/ISA-L/Jerasure (0x11D).
struct Gf256Field {
    uint16_t poly = 0x11BU;
    std::array<uint8_t, 65536U> mul_tbl{};
    std::array<uint8_t, 256U> inv_tbl{};

    explicit Gf256Field(uint16_t primitive_poly) noexcept : poly(primitive_poly) {
        for (unsigned a = 0U; a < 256U; ++a) {
            for (unsigned b = 0U; b < 256U; ++b) {
                uint16_t x = static_cast<uint16_t>(a);
                uint16_t y = static_cast<uint16_t>(b);
                uint16_t z = 0U;
                while (y != 0U) {
                    if ((y & 1U) != 0U) {
                        z ^= x;
                    }
                    const bool hi = (x & 0x80U) != 0U;
                    x = static_cast<uint16_t>(x << 1U);
                    if (hi) {
                        x ^= primitive_poly;
                    }
                    y >>= 1U;
                }
                mul_tbl[(a << 8U) | b] = static_cast<uint8_t>(z & 0xFFU);
            }
        }
        inv_tbl[0] = 0U;
        for (unsigned a = 1U; a < 256U; ++a) {
            for (unsigned b = 1U; b < 256U; ++b) {
                if (mul_tbl[(a << 8U) | b] == 1U) {
                    inv_tbl[a] = static_cast<uint8_t>(b);
                    break;
                }
            }
        }
    }

    inline uint8_t mul(uint8_t a, uint8_t b) const noexcept {
        return mul_tbl[(static_cast<size_t>(a) << 8U) | static_cast<size_t>(b)];
    }

    inline uint8_t inv(uint8_t a) const noexcept {
        return inv_tbl[a];
    }

    inline uint8_t div(uint8_t a, uint8_t b) const noexcept {
        return mul(a, inv(b));
    }

    inline void mul_region(uint8_t coeff, const uint8_t* src, uint8_t* dst, size_t len) const noexcept {
        if (coeff == 0U) {
            std::memset(dst, 0, len);
            return;
        }
        if (coeff == 1U) {
            if (dst != src) {
                std::memcpy(dst, src, len);
            }
            return;
        }
        const uint8_t* row = &mul_tbl[static_cast<size_t>(coeff) << 8U];
        for (size_t i = 0U; i < len; ++i) {
            dst[i] = row[src[i]];
        }
    }

    inline void muladd_region(uint8_t coeff, const uint8_t* src, uint8_t* dst, size_t len) const noexcept {
        if (coeff == 0U) {
            return;
        }
        if (coeff == 1U) {
            for (size_t i = 0U; i < len; ++i) {
                dst[i] ^= src[i];
            }
            return;
        }
        const uint8_t* row = &mul_tbl[static_cast<size_t>(coeff) << 8U];
        for (size_t i = 0U; i < len; ++i) {
            dst[i] ^= row[src[i]];
        }
    }

    // Invert an n x n matrix stored row-major. Returns false iff singular.
    bool invert_matrix(const std::vector<uint8_t>& mat, size_t n, std::vector<uint8_t>& inv_out) const {
        if (mat.size() != n * n) {
            return false;
        }
        std::vector<uint8_t> aug(n * 2U * n, 0U);
        for (size_t r = 0U; r < n; ++r) {
            for (size_t c = 0U; c < n; ++c) {
                aug[r * 2U * n + c] = mat[r * n + c];
            }
            aug[r * 2U * n + n + r] = 1U;
        }
        for (size_t col = 0U; col < n; ++col) {
            size_t pivot = col;
            while (pivot < n && aug[pivot * 2U * n + col] == 0U) {
                ++pivot;
            }
            if (pivot == n) {
                return false;
            }
            if (pivot != col) {
                for (size_t j = 0U; j < 2U * n; ++j) {
                    const uint8_t tmp = aug[col * 2U * n + j];
                    aug[col * 2U * n + j] = aug[pivot * 2U * n + j];
                    aug[pivot * 2U * n + j] = tmp;
                }
            }
            const uint8_t iv = inv(aug[col * 2U * n + col]);
            for (size_t j = 0U; j < 2U * n; ++j) {
                aug[col * 2U * n + j] = mul(aug[col * 2U * n + j], iv);
            }
            for (size_t r = 0U; r < n; ++r) {
                if (r == col) {
                    continue;
                }
                const uint8_t f = aug[r * 2U * n + col];
                if (f != 0U) {
                    for (size_t j = 0U; j < 2U * n; ++j) {
                        aug[r * 2U * n + j] ^= mul(f, aug[col * 2U * n + j]);
                    }
                }
            }
        }
        inv_out.assign(n * n, 0U);
        for (size_t r = 0U; r < n; ++r) {
            for (size_t c = 0U; c < n; ++c) {
                inv_out[r * n + c] = aug[r * 2U * n + n + c];
            }
        }
        return true;
    }

    size_t matrix_rank(std::vector<uint8_t> mat, size_t rows, size_t cols) const {
        size_t rank = 0U;
        for (size_t col = 0U; col < cols && rank < rows; ++col) {
            size_t piv = rank;
            while (piv < rows && mat[piv * cols + col] == 0U) {
                ++piv;
            }
            if (piv == rows) {
                continue;
            }
            if (piv != rank) {
                for (size_t j = col; j < cols; ++j) {
                    const uint8_t tmp = mat[rank * cols + j];
                    mat[rank * cols + j] = mat[piv * cols + j];
                    mat[piv * cols + j] = tmp;
                }
            }
            const uint8_t iv = inv(mat[rank * cols + col]);
            for (size_t j = col; j < cols; ++j) {
                mat[rank * cols + j] = mul(mat[rank * cols + j], iv);
            }
            for (size_t r = rank + 1U; r < rows; ++r) {
                const uint8_t f = mat[r * cols + col];
                if (f != 0U) {
                    for (size_t j = col; j < cols; ++j) {
                        mat[r * cols + j] ^= mul(f, mat[rank * cols + j]);
                    }
                }
            }
            ++rank;
        }
        return rank;
    }
};

} // namespace lynx_bench

#endif // LYNX_BENCH_GF256_HPP
