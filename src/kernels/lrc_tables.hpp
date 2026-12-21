// Split-nibble coefficient layout shared by AVX-512 and AdvSIMD.
#ifndef LYNX_KERNELS_LRC_TABLES_HPP
#define LYNX_KERNELS_LRC_TABLES_HPP

#include "core/lynx_internal.hpp"

#include <cstring>

namespace lynx_internal {

static inline void pack_lrc_gf16_tables(
    const uint16_t* matrix, std::size_t rows, std::size_t cols, uint8_t* scratch) noexcept {
    // Pack each coefficient's three split-nibble products in column order.
    for (std::size_t c = 0; c < cols; ++c) {
        for (std::size_t r = 0; r < rows; ++r) {
            const uint16_t cf = matrix[r * cols + c];
            const auto l = static_cast<uint8_t>(cf);
            const auto h = static_cast<uint8_t>(cf >> 8u);
            auto* m = scratch + 96u * (c * rows + r);
            const auto pack = [](uint8_t* dst, uint8_t v) {
                std::memcpy(dst, kGf8Tables.lo[v], 16u);
                std::memcpy(dst + 16u, kGf8Tables.hi[v], 16u);
            };
            pack(m, l);
            pack(m + 32u, kGf8Tables.x20[h]);
            pack(m + 64u, static_cast<uint8_t>(l ^ h));
        }
    }
}

} // namespace lynx_internal

#endif
