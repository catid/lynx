#pragma once

#include <lynx/lynx.h>
#include <vector>

inline std::vector<lynx_region_t> device_regions(uint32_t n, uint64_t bytes, uint64_t transfer) {
    std::vector<lynx_region_t> regions(n);
    for (uint32_t i = 0; i < n; ++i) {
        regions[i] = {i, i, 1, 1, 0, bytes, 0, 0, bytes, transfer};
    }
    return regions;
}
